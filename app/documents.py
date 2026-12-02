"""Versioned inspection documents with incremental retake (patch) recompute.

A *document* is created for every inspected frame and keeps everything needed
to re-judge defects after a region is re-photographed:

* the current corrected image (original frame with patches applied),
* the full int32 convolution-response map,
* the current defect mask,
* a monotonically increasing ``version`` and the list of applied patches.

Incremental recompute
---------------------
The 3x3 response at a pixel depends only on its 3x3 neighbourhood, so
replacing region ``R`` can only change responses inside ``R`` dilated by one
pixel.  :meth:`DocumentStore.apply_patch` therefore recomputes the response
only for that dilated region, writes it back into the stored full map, and
re-derives the global threshold (mean + 2*sigma, floored) and the mask from
the *complete* map.  The convolution is exact int32 arithmetic on the same
code path as a full re-run, so the resulting mask is pixel-identical to
running the original model on the merged image.

Concurrency
-----------
Each patch carries the ``base_version`` the client cut its crop from.  A patch
conflicts (HTTP 409) when its replacement region intersects any patch applied
*after* that base version; non-overlapping patches from the same base version
both apply, even when their convolution halos intersect, because the second
one is recomputed on the already-merged image.

Reads never block on a recompute: the committed state is an immutable
snapshot swapped in only after the new mask is fully computed, so readers
always see the most recent *successfully* generated mask, and a failed
recompute leaves the previously effective state untouched.
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import model as default_engine


class UnknownDocument(KeyError):
    """The document id is unknown (never existed, evicted, or expired)."""


class InvalidPatch(ValueError):
    """Patch geometry or base_version is not acceptable (HTTP 400)."""


class PatchConflict(RuntimeError):
    """The region was already patched after the caller's base version (409)."""

    def __init__(self, conflicts: list[dict], current_version: int) -> None:
        self.conflicts = conflicts
        self.current_version = current_version
        regions = ", ".join(
            f"{c['w']}x{c['h']}@({c['x']},{c['y']})->v{c['version']}"
            for c in conflicts
        )
        super().__init__(
            f"region was already patched after the base version: {regions}"
        )


@dataclass(frozen=True)
class PatchRecord:
    patch_id: str
    x: int
    y: int
    w: int
    h: int
    version: int  # document version *after* this patch was applied
    applied_at: float

    def as_dict(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "version": self.version,
            "applied_at": round(self.applied_at, 3),
        }


@dataclass(frozen=True)
class DocumentState:
    """Immutable snapshot; a new instance is swapped in on every commit.

    The arrays are never mutated after publication (apply_patch works on
    copies), so a reader holding this object sees a consistent mask forever.
    """

    version: int
    image: np.ndarray
    response: np.ndarray
    mask: np.ndarray
    digest: str
    stats: dict
    patches: tuple[PatchRecord, ...]


@dataclass(frozen=True)
class PatchOutcome:
    state: DocumentState
    record: PatchRecord
    recomputed_region: tuple[int, int, int, int]  # x0, y0, x1, y1


class _Document:
    __slots__ = ("document_id", "lock", "state", "created_at", "accessed_at")

    def __init__(self, document_id: str, state: DocumentState, now: float) -> None:
        self.document_id = document_id
        self.lock = threading.Lock()
        self.state = state
        self.created_at = now
        self.accessed_at = now


def _intersects(record: PatchRecord, x: int, y: int, w: int, h: int) -> bool:
    return (
        x < record.x + record.w
        and record.x < x + w
        and y < record.y + record.h
        and record.y < y + h
    )


class DocumentStore:
    def __init__(
        self,
        width: int,
        height: int,
        engine=default_engine,
        clock: Callable[[], float] = time.monotonic,
        ttl_seconds: float = 900.0,
        capacity: int = 32,
        compute_delay_seconds: float = 0.0,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.width = width
        self.height = height
        self._engine = engine
        self._clock = clock
        self.ttl_seconds = ttl_seconds
        self.capacity = capacity
        # Demo hook: artificial delay inside the commit section so the
        # read-during-recompute behaviour is observable (default 0).
        self.compute_delay_seconds = compute_delay_seconds
        self._lock = threading.Lock()
        self._docs: dict[str, _Document] = {}
        self._events: deque[dict] = deque(maxlen=200)

    # -- helpers -------------------------------------------------------
    def _now(self) -> float:
        return self._clock()

    def _event(self, kind: str, **fields) -> None:
        self._events.append({"kind": kind, "at": round(self._now(), 6), **fields})

    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    # -- lifecycle -----------------------------------------------------
    def create(self, image: np.ndarray) -> tuple[str, DocumentState]:
        """Start a new versioned document from a freshly inspected frame."""
        if image.shape != (self.height, self.width):
            raise ValueError(
                f"image is {image.shape[1]}x{image.shape[0]}, "
                f"expected {self.width}x{self.height}"
            )
        response = self._engine.convolve_response(image)
        mask, stats = self._engine.mask_from_response(response)
        state = DocumentState(
            version=1,
            image=image.copy(),
            response=response,
            mask=mask,
            digest=hashlib.sha256(mask.tobytes()).hexdigest(),
            stats=stats,
            patches=(),
        )
        document_id = uuid.uuid4().hex
        with self._lock:
            self._evict_for_capacity_locked()
            self._docs[document_id] = _Document(document_id, state, self._now())
        self._event("document_created", document_id=document_id)
        return document_id, state

    def get(self, document_id: str) -> DocumentState:
        """Return the last committed state; never blocks on a recompute."""
        doc = self._docs.get(document_id)  # atomic under the GIL
        if doc is None:
            raise UnknownDocument(document_id)
        doc.accessed_at = self._now()
        return doc.state

    def apply_patch(
        self,
        document_id: str,
        patch: np.ndarray,
        x: int,
        y: int,
        base_version: int,
    ) -> PatchOutcome:
        """Merge a retake crop into the document and recompute incrementally.

        Raises :class:`UnknownDocument`, :class:`InvalidPatch` (geometry or
        base version) or :class:`PatchConflict` (region already patched after
        ``base_version``).  Any engine failure propagates and leaves the
        previously committed state fully effective.
        """
        doc = self._docs.get(document_id)
        if doc is None:
            raise UnknownDocument(document_id)
        patch_h, patch_w = patch.shape
        if x < 0 or y < 0 or x + patch_w > self.width or y + patch_h > self.height:
            raise InvalidPatch(
                f"patch {patch_w}x{patch_h} at ({x},{y}) does not fit inside "
                f"a {self.width}x{self.height} image"
            )

        with doc.lock:
            state = doc.state
            if base_version < 1 or base_version > state.version:
                raise InvalidPatch(
                    f"base_version {base_version} is not a known version "
                    f"(current version is {state.version})"
                )
            conflicts = [
                p.as_dict()
                for p in state.patches
                if p.version > base_version
                and _intersects(p, x, y, patch_w, patch_h)
            ]
            if conflicts:
                self._event(
                    "patch_conflict",
                    document_id=document_id,
                    base_version=base_version,
                    current_version=state.version,
                    region={"x": x, "y": y, "w": patch_w, "h": patch_h},
                )
                raise PatchConflict(conflicts, state.version)

            if self.compute_delay_seconds > 0:
                time.sleep(self.compute_delay_seconds)

            try:
                merged = state.image.copy()
                merged[y : y + patch_h, x : x + patch_w] = patch
                # Only the replaced region dilated by one pixel can change:
                # recompute exactly that slice of the response map.
                rx0 = max(0, x - 1)
                ry0 = max(0, y - 1)
                rx1 = min(self.width, x + patch_w + 1)
                ry1 = min(self.height, y + patch_h + 1)
                response = state.response.copy()
                response[ry0:ry1, rx0:rx1] = self._engine.convolve_response_region(
                    merged, ry0, ry1, rx0, rx1
                )
                mask, stats = self._engine.mask_from_response(response)
            except Exception:
                # The committed state is untouched; the old mask stays live.
                self._event(
                    "patch_failed",
                    document_id=document_id,
                    version=state.version,
                )
                raise

            record = PatchRecord(
                patch_id=uuid.uuid4().hex,
                x=x,
                y=y,
                w=patch_w,
                h=patch_h,
                version=state.version + 1,
                applied_at=self._now(),
            )
            new_state = DocumentState(
                version=state.version + 1,
                image=merged,
                response=response,
                mask=mask,
                digest=hashlib.sha256(mask.tobytes()).hexdigest(),
                stats=stats,
                patches=state.patches + (record,),
            )
            doc.state = new_state  # atomic swap: readers see old or new, never both
            doc.accessed_at = self._now()
            self._event(
                "patch_applied",
                document_id=document_id,
                version=new_state.version,
                base_version=base_version,
                region={"x": x, "y": y, "w": patch_w, "h": patch_h},
                recomputed={"x0": rx0, "y0": ry0, "x1": rx1, "y1": ry1},
            )
            return PatchOutcome(
                state=new_state,
                record=record,
                recomputed_region=(rx0, ry0, rx1, ry1),
            )

    # -- maintenance ---------------------------------------------------
    def _evict_for_capacity_locked(self) -> None:
        while len(self._docs) >= self.capacity:
            victim_id = min(
                self._docs, key=lambda k: self._docs[k].accessed_at
            )
            self._docs.pop(victim_id)
            self._event("document_evicted", document_id=victim_id, reason="capacity")

    def sweep(self) -> list[str]:
        """Drop documents that have been idle longer than the TTL."""
        now = self._now()
        evicted: list[str] = []
        with self._lock:
            for document_id, doc in list(self._docs.items()):
                if doc.lock.locked():
                    continue  # a recompute is in flight; leave it alone
                if now - doc.accessed_at > self.ttl_seconds:
                    self._docs.pop(document_id)
                    evicted.append(document_id)
                    self._event(
                        "document_expired", document_id=document_id, reason="idle_ttl"
                    )
        return evicted

    # -- introspection -------------------------------------------------
    def list_documents(self) -> list[dict]:
        now = self._now()
        with self._lock:
            docs = list(self._docs.values())
        return [
            {
                "document_id": doc.document_id,
                "version": doc.state.version,
                "patch_count": len(doc.state.patches),
                "mask_digest": doc.state.digest,
                "idle_seconds": round(max(0.0, now - doc.accessed_at), 3),
            }
            for doc in sorted(docs, key=lambda d: d.created_at)
        ]

    def snapshot(self) -> dict:
        items = self.list_documents()
        return {
            "count": len(items),
            "capacity": self.capacity,
            "ttl_seconds": self.ttl_seconds,
            "documents": items[:50],
        }
