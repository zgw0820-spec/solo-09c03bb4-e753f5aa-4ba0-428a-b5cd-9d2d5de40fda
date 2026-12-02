"""FastAPI inspection service: fixed-size grayscale uploads -> defect masks.

The HTTP layer is deliberately thin around :class:`app.slots.SlotManager`:
reserve a slot *before* running the model so a full pair never triggers
inference, then commit or abort.  Readers claim a published result once and
stream it back from shared memory; a dropped stream releases the claim in a
``finally`` block.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import model as default_model
from .config import Settings
from .documents import (
    DocumentStore,
    InvalidPatch,
    PatchConflict,
    UnknownDocument,
)
from .imaging import (
    ImageRejected,
    dump_grayscale_png,
    load_grayscale_png,
    load_patch_png,
)
from .slots import ClaimRejected, SlotManager, SlotsExhausted

MAX_DELAY_MS = 5000
MIN_CHUNK = 256
MAX_CHUNK = 1_048_576


def create_app(
    settings: Optional[Settings] = None,
    model: Callable = default_model.infer,
    clock: Callable[[], float] = time.monotonic,
    patch_engine=None,
) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        slots = SlotManager(
            width=settings.width,
            height=settings.height,
            capacity=settings.capacity,
            prefix=settings.shm_prefix,
            clock=clock,
            claim_idle_timeout=settings.claim_idle_timeout,
        )
        documents = DocumentStore(
            width=settings.width,
            height=settings.height,
            engine=patch_engine or default_model,
            clock=clock,
            ttl_seconds=settings.document_ttl_seconds,
            capacity=settings.document_capacity,
            compute_delay_seconds=settings.patch_compute_delay_seconds,
        )
        app.state.slots = slots
        app.state.documents = documents
        app.state.settings = settings
        app.state.model = model
        app.state.model_runs = 0
        app.state.inspect_requests = 0
        app.state.sweeper_stop = asyncio.Event()
        app.state.active_streams = 0
        app.state.stats_lock = threading.Lock()

        async def sweeper() -> None:
            # Lazy expiry also runs on every state transition; this task keeps
            # /api/state honest for idle clients and logs nothing when idle.
            while not app.state.sweeper_stop.is_set():
                try:
                    await asyncio.sleep(settings.sweep_interval)
                    slots.sweep()
                    documents.sweep()
                except asyncio.CancelledError:
                    break
                except Exception:  # pragma: no cover - sweeper must not die
                    continue

        task = asyncio.create_task(sweeper())
        try:
            yield
        finally:
            app.state.sweeper_stop.set()
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            # Streaming generators may still be suspended when shutdown starts;
            # give their ``finally`` a moment to release claims before the
            # segments are unmapped.
            if app.state.active_streams:
                deadline = time.monotonic() + 5.0
                while (
                    app.state.active_streams
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.02)
            slots.close()

    app = FastAPI(title="Grayscale Defect Inspection", lifespan=lifespan)

    # -- helpers -------------------------------------------------------
    def slots() -> SlotManager:
        return app.state.slots

    def documents() -> DocumentStore:
        return app.state.documents

    def error(status: int, code: str, message: str, **extra) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={"error": {"code": code, "message": message, **extra}},
        )

    # -- pages / diagnostics ------------------------------------------
    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "width": settings.width,
            "height": settings.height,
            "ttl_seconds": settings.ttl_seconds,
            "capacity": settings.capacity,
        }

    @app.get("/api/state")
    def state():
        snap = slots().snapshot()
        return {
            **snap,
            "width": settings.width,
            "height": settings.height,
            "ttl_seconds": settings.ttl_seconds,
            "claim_idle_timeout": settings.claim_idle_timeout,
            "model_runs": app.state.model_runs,
            "inspect_requests": app.state.inspect_requests,
            "active_streams": app.state.active_streams,
            "documents": documents().snapshot(),
            "events": slots().events()[-30:],
            "document_events": documents().events()[-30:],
        }

    @app.get("/api/results")
    def list_results():
        return {"results": slots().list_published()}

    @app.get("/api/results/{result_id}")
    def get_result(result_id: str):
        info = slots().lookup(result_id)
        if info is None:
            return error(404, "unknown_result", "unknown result")
        return info

    # -- produce -------------------------------------------------------
    @app.post("/api/inspect")
    def inspect(file: UploadFile = File(...)):
        with app.state.stats_lock:
            app.state.inspect_requests += 1
        payload = file.file.read(settings.max_upload_bytes + 1)
        if len(payload) > settings.max_upload_bytes:
            return error(
                413,
                "payload_too_large",
                f"upload exceeds {settings.max_upload_bytes} bytes",
            )
        try:
            pixels = load_grayscale_png(
                payload, settings.height, settings.width
            )
        except ImageRejected as exc:
            return error(400, "invalid_image", str(exc))

        # Reserve before inference: if both slots are busy we must not run the
        # model at all.  The reservation also covers the inference window.
        try:
            reservation = slots().reserve()
        except SlotsExhausted:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": "1"},
                content={
                    "error": {
                        "code": "slots_full",
                        "message": "both shared-memory slots are busy; "
                        "retry shortly (model was not run)",
                        "retry_after_seconds": 1,
                    }
                },
            )

        try:
            mask, stats = app.state.model(pixels)
            with app.state.stats_lock:
                app.state.model_runs += 1
            document_id, _ = documents().create(pixels)
            published = slots().commit(
                reservation, mask, settings.ttl_seconds, stats
            )
        except Exception as exc:
            slots().abort(reservation)
            return error(500, "model_failed", f"inference failed: {exc}")

        return {
            "result_id": published.result_id,
            "slot": published.slot_index,
            "width": settings.width,
            "height": settings.height,
            "size": settings.width * settings.height,
            "ttl_seconds": published.ttl_seconds,
            "digest": published.digest,
            "stats": stats,
            "document_id": document_id,
            "document_version": 1,
            "document_url": f"/api/documents/{document_id}",
            "document_image_url": f"/api/documents/{document_id}/image.png",
            "document_mask_url": f"/api/documents/{document_id}/mask.png",
            "claim_url": f"/api/results/{published.result_id}/claim",
            "read_url": f"/api/results/{published.result_id}/stream",
        }

    # -- documents / retake patches ------------------------------------
    def document_payload(document_id: str, state) -> dict:
        return {
            "document_id": document_id,
            "version": state.version,
            "width": settings.width,
            "height": settings.height,
            "mask_digest": state.digest,
            "stats": state.stats,
            "patches": [p.as_dict() for p in state.patches],
            "image_url": f"/api/documents/{document_id}/image.png",
            "mask_url": f"/api/documents/{document_id}/mask.png",
            "patch_url": f"/api/documents/{document_id}/patches",
        }

    @app.get("/api/documents")
    def list_documents():
        return {"documents": documents().list_documents()}

    @app.get("/api/documents/{document_id}")
    def get_document(document_id: str):
        try:
            state = documents().get(document_id)
        except UnknownDocument:
            return error(404, "unknown_document", "unknown document")
        return document_payload(document_id, state)

    @app.get("/api/documents/{document_id}/image.png")
    def document_image(document_id: str):
        """The current corrected grayscale image (last committed version)."""
        try:
            state = documents().get(document_id)
        except UnknownDocument:
            return error(404, "unknown_document", "unknown document")
        return Response(
            content=dump_grayscale_png(state.image),
            media_type="image/png",
            headers={
                "X-Document-Version": str(state.version),
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/documents/{document_id}/mask.png")
    def document_mask(document_id: str):
        """The most recent *successfully generated* full mask.

        Reads never wait for an in-flight recompute: while a patch is being
        computed this keeps returning the previously committed mask.
        """
        try:
            state = documents().get(document_id)
        except UnknownDocument:
            return error(404, "unknown_document", "unknown document")
        return Response(
            content=dump_grayscale_png(state.mask),
            media_type="image/png",
            headers={
                "X-Document-Version": str(state.version),
                "X-Mask-Digest": state.digest,
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/documents/{document_id}/patches")
    def patch_document(
        document_id: str,
        file: UploadFile = File(...),
        x: int = Form(...),
        y: int = Form(...),
        base_version: int = Form(...),
    ):
        """Apply a retake crop at (x, y) and recompute the mask incrementally.

        Only the replaced region dilated by one pixel has its convolution
        response recomputed; the resulting full mask is pixel-identical to
        re-running the model on the merged image.  If the region was already
        patched after ``base_version`` the request is rejected as a conflict.
        """
        payload = file.file.read(settings.max_upload_bytes + 1)
        if len(payload) > settings.max_upload_bytes:
            return error(
                413,
                "payload_too_large",
                f"upload exceeds {settings.max_upload_bytes} bytes",
            )
        try:
            patch = load_patch_png(payload, settings.width, settings.height)
        except ImageRejected as exc:
            return error(400, "invalid_image", str(exc))

        try:
            outcome = documents().apply_patch(
                document_id, patch, x, y, base_version
            )
        except UnknownDocument:
            return error(404, "unknown_document", "unknown document")
        except InvalidPatch as exc:
            return error(400, "invalid_patch", str(exc))
        except PatchConflict as exc:
            return error(
                409,
                "region_conflict",
                str(exc),
                conflicts=exc.conflicts,
                current_version=exc.current_version,
            )
        except Exception as exc:
            # The previously committed image/mask remain fully effective.
            return error(500, "patch_failed", f"recompute failed: {exc}")

        state = outcome.state
        rx0, ry0, rx1, ry1 = outcome.recomputed_region
        return {
            "document_id": document_id,
            "version": state.version,
            "patch": outcome.record.as_dict(),
            "recomputed_region": {"x0": rx0, "y0": ry0, "x1": rx1, "y1": ry1},
            "mask_digest": state.digest,
            "stats": state.stats,
            "image_url": f"/api/documents/{document_id}/image.png",
            "mask_url": f"/api/documents/{document_id}/mask.png",
        }

    # -- consume -------------------------------------------------------
    @app.post("/api/results/{result_id}/claim")
    def claim(result_id: str, owner: Optional[str] = None):
        try:
            claimed = slots().claim(result_id, owner=owner)
        except ClaimRejected as exc:
            status = 409 if exc.code in {"already_claimed", "claim_not_held"} else 410
            return error(status, exc.code, str(exc))
        return {
            "result_id": claimed.result_id,
            "claim_token": claimed.claim_token,
            "shm_name": claimed.shm_name,
            "size": claimed.size,
            "width": claimed.width,
            "height": claimed.height,
            "digest": claimed.digest,
            "stats": claimed.stats,
            "claimed_at_monotonic": claimed.claimed_at,
            "publish_expires_at_monotonic": claimed.publish_expires_at,
            "note": "the claim survives the publish deadline until released",
        }

    @app.post("/api/results/{result_id}/release")
    def release(result_id: str, body: dict):
        token = body.get("claim_token")
        if not token:
            return error(400, "missing_claim_token", "claim_token is required")
        return slots().release(result_id, token)

    @app.get("/api/results/{result_id}/stream")
    async def stream(
        result_id: str,
        request: Request,
        token: str = Query(..., min_length=1),
        chunk_size: int = Query(4096),
        delay_ms: int = Query(0),
    ):
        try:
            claim_view = slots().validate_claim(result_id, token)
        except ClaimRejected as exc:
            return error(409, exc.code, str(exc))

        chunk = max(MIN_CHUNK, min(chunk_size, MAX_CHUNK))
        delay = max(0, min(delay_ms, MAX_DELAY_MS)) / 1000.0

        async def body():
            offset = 0
            app.state.active_streams += 1
            try:
                while offset < claim_view.size:
                    if await request.is_disconnected():
                        break
                    try:
                        part = slots().read_chunk(
                            result_id,
                            token,
                            offset,
                            min(chunk, claim_view.size - offset),
                        )
                    except ClaimRejected:
                        # The idle reaper reclaimed a dead reader's slot; stop
                        # cleanly.  The release below is then a harmless no-op.
                        break
                    if not part:
                        break
                    offset += len(part)
                    yield part
                    if delay:
                        await asyncio.sleep(delay)
            finally:
                # Completion, client disconnect and server cancellation all
                # land here; the token makes a delayed duplicate harmless.
                app.state.active_streams -= 1
                slots().release(result_id, token)

        headers = {
            "X-Mask-Digest": claim_view.digest,
            "X-Mask-Size": str(claim_view.size),
            "X-Mask-Width": str(claim_view.width),
            "X-Mask-Height": str(claim_view.height),
            "Cache-Control": "no-store",
            "Content-Length": str(claim_view.size),
        }
        return StreamingResponse(
            body(), media_type="application/octet-stream", headers=headers
        )

    @app.get("/api/results/{result_id}/mask")
    def mask_bytes(result_id: str, token: str = Query(..., min_length=1)):
        """One-shot whole-mask read for simple clients (still one claim)."""
        try:
            claim_view = slots().validate_claim(result_id, token)
        except ClaimRejected as exc:
            return error(409, exc.code, str(exc))
        try:
            data = slots().drain(result_id, token, chunk_size=65536)
        except ClaimRejected as exc:
            return error(409, exc.code, str(exc))
        finally:
            slots().release(result_id, token)
        if hashlib.sha256(data).hexdigest() != claim_view.digest:
            return error(500, "digest_mismatch", "shared-memory payload was corrupted")
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={"X-Mask-Digest": claim_view.digest, "Cache-Control": "no-store"},
        )

    @app.get("/")
    def index():
        from fastapi.responses import FileResponse

        return FileResponse(_static_dir() / "index.html")

    app.mount("/static", StaticFiles(directory=str(_static_dir())), name="static")
    return app


def _static_dir():
    from pathlib import Path

    return Path(__file__).resolve().parent / "static"


app = create_app()
