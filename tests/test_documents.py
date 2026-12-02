"""Tests for the retake/patch workflow: incremental recompute, conflicts,
read-during-compute and failure preservation."""

import hashlib
import io
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import model
from app.config import Settings
from app.documents import (
    DocumentStore,
    InvalidPatch,
    PatchConflict,
    UnknownDocument,
)
from app.main import create_app


def png(pixels: np.ndarray, mode: str = "L") -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode=mode).save(buffer, format="PNG")
    return buffer.getvalue()


def decode_png(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        return np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(
            image.size[1], image.size[0]
        ).copy()


def frame(seed: int = 0, size: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(70, 110, size=(size, size), dtype=np.uint8)
    pixels[3:6, 3:6] = 250  # a bright defect
    pixels[11:13, 12:14] = 5  # a dark defect
    return pixels


def patch_pixels(seed: int, h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(70, 110, size=(h, w), dtype=np.uint8)
    pixels[h // 2, w // 2] = 245  # give the retake its own defect
    return pixels


def settings(**overrides) -> Settings:
    base = dict(width=16, height=16, ttl_seconds=5.0, capacity=2)
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def app():
    application = create_app(settings=settings())
    with TestClient(application) as client:
        yield application, client


def inspect(client, seed=0):
    res = client.post(
        "/api/inspect",
        files={"file": ("in.png", png(frame(seed)), "image/png")},
    )
    assert res.status_code == 200, res.text
    return res.json()


def submit_patch(client, document_id, patch, x, y, base_version):
    return client.post(
        f"/api/documents/{document_id}/patches",
        files={"file": ("patch.png", png(patch), "image/png")},
        data={"x": str(x), "y": str(y), "base_version": str(base_version)},
    )


# -- model-level: the region slice is identical to the full map -------------

def test_region_convolution_matches_full_map():
    rng = np.random.default_rng(0)
    for _ in range(40):
        img = rng.integers(0, 256, size=(24, 24), dtype=np.uint8)
        full = model.convolve_response(img)
        y0 = int(rng.integers(0, 20))
        x0 = int(rng.integers(0, 20))
        y1 = int(rng.integers(y0 + 1, 25))
        x1 = int(rng.integers(x0 + 1, 25))
        region = model.convolve_response_region(img, y0, y1, x0, x1)
        assert np.array_equal(region, full[y0:y1, x0:x1])


def test_region_convolution_rejects_out_of_bounds():
    img = np.zeros((8, 8), dtype=np.uint8)
    with pytest.raises(ValueError):
        model.convolve_response_region(img, -1, 4, 0, 4)
    with pytest.raises(ValueError):
        model.convolve_response_region(img, 0, 4, 6, 9)


# -- store-level: incremental recompute equals a full re-run ----------------

@pytest.mark.parametrize(
    "x,y,w,h",
    [
        (4, 4, 4, 4),      # interior
        (0, 0, 5, 5),      # top-left corner (halo clipped)
        (11, 11, 5, 5),    # bottom-right corner (halo clipped)
        (0, 6, 16, 3),     # full-width band touching both vertical edges
        (7, 7, 1, 1),      # single pixel
        (0, 0, 16, 16),    # whole frame
    ],
)
def test_patch_mask_matches_full_rerun(x, y, w, h):
    store = DocumentStore(16, 16)
    base = frame(seed=1)
    document_id, initial = store.create(base)
    assert initial.version == 1

    patch = patch_pixels(seed=2, h=h, w=w)
    outcome = store.apply_patch(document_id, patch, x, y, base_version=1)

    merged = base.copy()
    merged[y : y + h, x : x + w] = patch
    expected_mask, _ = model.infer(merged)

    state = outcome.state
    assert state.version == 2
    assert np.array_equal(state.image, merged)
    assert np.array_equal(state.response, model.convolve_response(merged))
    assert np.array_equal(state.mask, expected_mask)
    assert state.digest == hashlib.sha256(expected_mask.tobytes()).hexdigest()
    # The recomputed region is exactly the patch dilated by one pixel.
    rx0, ry0, rx1, ry1 = outcome.recomputed_region
    assert (rx0, ry0) == (max(0, x - 1), max(0, y - 1))
    assert (rx1, ry1) == (min(16, x + w + 1), min(16, y + h + 1))


def test_sequential_patches_match_full_rerun():
    store = DocumentStore(16, 16)
    base = frame(seed=3)
    document_id, _ = store.create(base)
    merged = base.copy()

    for i, (x, y, w, h) in enumerate([(2, 2, 4, 4), (9, 9, 3, 5), (0, 12, 6, 4)]):
        patch = patch_pixels(seed=10 + i, h=h, w=w)
        outcome = store.apply_patch(document_id, patch, x, y, base_version=i + 1)
        merged[y : y + h, x : x + w] = patch
        expected_mask, _ = model.infer(merged)
        assert np.array_equal(outcome.state.mask, expected_mask)
        assert outcome.state.version == i + 2


def test_adjacent_patches_from_same_version_both_apply():
    """Two windows patch from the same version: non-overlapping regions both
    take effect even though their convolution halos intersect."""
    store = DocumentStore(16, 16)
    base = frame(seed=4)
    document_id, _ = store.create(base)

    patch_a = patch_pixels(seed=20, h=4, w=4)
    patch_b = patch_pixels(seed=21, h=4, w=4)
    # A covers x[2,6), B covers x[6,10): regions touch but do not overlap,
    # while their 1-pixel halos (x[1,7) and x[5,11)) do intersect.
    out_a = store.apply_patch(document_id, patch_a, x=2, y=5, base_version=1)
    out_b = store.apply_patch(document_id, patch_b, x=6, y=5, base_version=1)

    assert out_a.state.version == 2
    assert out_b.state.version == 3
    merged = base.copy()
    merged[5:9, 2:6] = patch_a
    merged[5:9, 6:10] = patch_b
    expected_mask, _ = model.infer(merged)
    assert np.array_equal(out_b.state.mask, expected_mask)
    assert len(out_b.state.patches) == 2


def test_overlapping_patch_from_same_version_conflicts():
    store = DocumentStore(16, 16)
    base = frame(seed=5)
    document_id, _ = store.create(base)
    store.apply_patch(document_id, patch_pixels(30, 6, 6), x=2, y=2, base_version=1)

    with pytest.raises(PatchConflict) as err:
        store.apply_patch(
            document_id, patch_pixels(31, 6, 6), x=4, y=4, base_version=1
        )
    assert err.value.current_version == 2
    assert len(err.value.conflicts) == 1
    assert err.value.conflicts[0]["version"] == 2

    # The failed patch changed nothing.
    state = store.get(document_id)
    assert state.version == 2
    assert len(state.patches) == 1

    # A window that has seen version 2 may patch the same region.
    outcome = store.apply_patch(
        document_id, patch_pixels(31, 6, 6), x=4, y=4, base_version=2
    )
    assert outcome.state.version == 3


def test_patch_geometry_and_base_version_validated():
    store = DocumentStore(16, 16)
    document_id, _ = store.create(frame(seed=6))
    patch = patch_pixels(40, 4, 4)
    with pytest.raises(InvalidPatch):
        store.apply_patch(document_id, patch, x=13, y=0, base_version=1)  # 13+4>16
    with pytest.raises(InvalidPatch):
        store.apply_patch(document_id, patch, x=-1, y=0, base_version=1)
    with pytest.raises(InvalidPatch):
        store.apply_patch(document_id, patch, x=0, y=0, base_version=0)
    with pytest.raises(InvalidPatch):
        store.apply_patch(document_id, patch, x=0, y=0, base_version=2)
    with pytest.raises(UnknownDocument):
        store.apply_patch("nope", patch, x=0, y=0, base_version=1)
    with pytest.raises(UnknownDocument):
        store.get("nope")


def test_failed_recompute_preserves_committed_state():
    class BrokenRegionEngine:
        def convolve_response(self, pixels):
            return model.convolve_response(pixels)

        def mask_from_response(self, response):
            return model.mask_from_response(response)

        def convolve_response_region(self, pixels, y0, y1, x0, x1):
            raise RuntimeError("simulated recompute failure")

    store = DocumentStore(16, 16, engine=BrokenRegionEngine())
    document_id, initial = store.create(frame(seed=7))
    with pytest.raises(RuntimeError, match="simulated"):
        store.apply_patch(document_id, patch_pixels(50, 4, 4), x=4, y=4, base_version=1)

    state = store.get(document_id)
    assert state.version == 1
    assert state.digest == initial.digest
    assert np.array_equal(state.mask, initial.mask)
    assert any(e["kind"] == "patch_failed" for e in store.events())


def test_read_during_recompute_sees_last_committed_mask():
    release_compute = threading.Event()
    entered_compute = threading.Event()

    class BlockingEngine:
        def convolve_response(self, pixels):
            return model.convolve_response(pixels)

        def mask_from_response(self, response):
            return model.mask_from_response(response)

        def convolve_response_region(self, pixels, y0, y1, x0, x1):
            entered_compute.set()
            assert release_compute.wait(timeout=5)
            return model.convolve_response_region(pixels, y0, y1, x0, x1)

    store = DocumentStore(16, 16, engine=BlockingEngine())
    document_id, initial = store.create(frame(seed=8))

    outcome = {}
    def run_patch():
        outcome["result"] = store.apply_patch(
            document_id, patch_pixels(60, 4, 4), x=4, y=4, base_version=1
        )

    worker = threading.Thread(target=run_patch)
    worker.start()
    assert entered_compute.wait(timeout=5)

    # While the recompute is stuck, readers still get the previous full mask.
    mid = store.get(document_id)
    assert mid.version == 1
    assert mid.digest == initial.digest
    assert np.array_equal(mid.mask, initial.mask)

    release_compute.set()
    worker.join(timeout=5)
    assert store.get(document_id).version == 2


def test_document_idle_ttl_and_capacity_eviction():
    now = [1000.0]
    store = DocumentStore(
        16, 16, clock=lambda: now[0], ttl_seconds=10.0, capacity=2
    )
    first, _ = store.create(frame(seed=9))
    now[0] += 1.0
    second, _ = store.create(frame(seed=10))
    now[0] += 1.0
    third, _ = store.create(frame(seed=11))  # capacity 2 -> evicts the oldest
    with pytest.raises(UnknownDocument):
        store.get(first)
    assert store.get(second).version == 1
    assert store.get(third).version == 1

    now[0] += 11.0  # everything idle past the TTL
    evicted = store.sweep()
    assert set(evicted) == {second, third}
    assert store.snapshot()["count"] == 0


# -- API-level ----------------------------------------------------------------

def test_inspect_creates_document_and_initial_mask_matches(app):
    _, client = app
    body = inspect(client, seed=100)
    assert body["document_id"]
    assert body["document_version"] == 1

    doc = client.get(f"/api/documents/{body['document_id']}").json()
    assert doc["version"] == 1
    assert doc["patches"] == []
    # The document mask is byte-identical to the slot-published mask.
    assert doc["mask_digest"] == body["digest"]

    res = client.get(f"/api/documents/{body['document_id']}/mask.png")
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert res.headers["x-mask-digest"] == body["digest"]
    mask = decode_png(res.content)
    expected, _ = model.infer(frame(seed=100))
    assert np.array_equal(mask, expected)

    img_res = client.get(f"/api/documents/{body['document_id']}/image.png")
    assert np.array_equal(decode_png(img_res.content), frame(seed=100))


def test_api_patch_flow_matches_full_rerun(app):
    _, client = app
    body = inspect(client, seed=101)
    document_id = body["document_id"]

    patch = patch_pixels(seed=102, h=5, w=6)
    res = submit_patch(client, document_id, patch, x=3, y=8, base_version=1)
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["version"] == 2
    assert out["recomputed_region"] == {"x0": 2, "y0": 7, "x1": 10, "y1": 14}

    merged = frame(seed=101)
    merged[8:13, 3:9] = patch
    expected_mask, _ = model.infer(merged)
    served = decode_png(client.get(out["mask_url"]).content)
    assert np.array_equal(served, expected_mask)
    assert out["mask_digest"] == hashlib.sha256(expected_mask.tobytes()).hexdigest()

    doc = client.get(f"/api/documents/{document_id}").json()
    assert doc["version"] == 2
    assert len(doc["patches"]) == 1
    assert doc["patches"][0]["x"] == 3 and doc["patches"][0]["y"] == 8


def test_api_adjacent_and_overlapping_patches(app):
    """Adjacent crops from the same version both apply; overlapping ones get
    a 409 conflict; the final mask equals a full model re-run."""
    _, client = app
    body = inspect(client, seed=103)
    document_id = body["document_id"]

    patch_a = patch_pixels(seed=104, h=4, w=4)
    patch_b = patch_pixels(seed=105, h=4, w=4)
    res_a = submit_patch(client, document_id, patch_a, x=2, y=5, base_version=1)
    assert res_a.status_code == 200, res_a.text
    # Adjacent (touching) region, same base version: must succeed.
    res_b = submit_patch(client, document_id, patch_b, x=6, y=5, base_version=1)
    assert res_b.status_code == 200, res_b.text
    assert res_b.json()["version"] == 3

    # Overlapping region, still the stale base version 1: must conflict.
    res_c = submit_patch(
        client, document_id, patch_pixels(seed=106, h=6, w=6), x=4, y=4, base_version=1
    )
    assert res_c.status_code == 409
    err = res_c.json()["error"]
    assert err["code"] == "region_conflict"
    assert err["current_version"] == 3
    assert len(err["conflicts"]) == 2  # overlaps both A (v2) and B (v3)

    # The conflict changed nothing.
    doc = client.get(f"/api/documents/{document_id}").json()
    assert doc["version"] == 3
    assert len(doc["patches"]) == 2

    merged = frame(seed=103)
    merged[5:9, 2:6] = patch_a
    merged[5:9, 6:10] = patch_b
    expected_mask, _ = model.infer(merged)
    served = decode_png(client.get(doc["mask_url"]).content)
    assert np.array_equal(served, expected_mask)

    # Same region is fine for a client that has caught up to version 3.
    res_d = submit_patch(
        client, document_id, patch_pixels(seed=106, h=6, w=6), x=4, y=4, base_version=3
    )
    assert res_d.status_code == 200, res_d.text
    merged[4:10, 4:10] = patch_pixels(seed=106, h=6, w=6)
    expected_mask, _ = model.infer(merged)
    served = decode_png(client.get(doc["mask_url"]).content)
    assert np.array_equal(served, expected_mask)


def test_api_patch_validation_errors(app):
    _, client = app
    body = inspect(client, seed=107)
    document_id = body["document_id"]
    patch = patch_pixels(seed=108, h=4, w=4)

    res = submit_patch(client, document_id, patch, x=14, y=0, base_version=1)
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_patch"

    res = submit_patch(client, document_id, patch, x=0, y=0, base_version=9)
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_patch"

    res = submit_patch(client, "no-such-doc", patch, x=0, y=0, base_version=1)
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "unknown_document"

    rgb = np.dstack([patch, patch, patch])
    res = client.post(
        f"/api/documents/{document_id}/patches",
        files={"file": ("p.png", png(rgb, mode="RGB"), "image/png")},
        data={"x": "0", "y": "0", "base_version": "1"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_image"

    res = client.post(
        f"/api/documents/{document_id}/patches",
        files={"file": ("p.png", b"not a png", "image/png")},
        data={"x": "0", "y": "0", "base_version": "1"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_image"


def test_api_failed_patch_keeps_previous_mask():
    class BrokenEngine:
        def convolve_response(self, pixels):
            return model.convolve_response(pixels)

        def mask_from_response(self, response):
            return model.mask_from_response(response)

        def convolve_response_region(self, pixels, y0, y1, x0, x1):
            raise RuntimeError("boom")

    application = create_app(settings=settings(), patch_engine=BrokenEngine())
    with TestClient(application) as client:
        body = inspect(client, seed=109)
        document_id = body["document_id"]
        res = submit_patch(
            client, document_id, patch_pixels(110, 4, 4), x=4, y=4, base_version=1
        )
        assert res.status_code == 500
        assert res.json()["error"]["code"] == "patch_failed"

        doc = client.get(f"/api/documents/{document_id}").json()
        assert doc["version"] == 1
        assert doc["mask_digest"] == body["digest"]
        mask_res = client.get(f"/api/documents/{document_id}/mask.png")
        assert mask_res.status_code == 200
        assert mask_res.headers["x-mask-digest"] == body["digest"]


def test_api_mask_readable_while_patch_computes():
    application = create_app(
        settings=settings(patch_compute_delay_seconds=0.8)
    )
    with TestClient(application) as client:
        body = inspect(client, seed=111)
        document_id = body["document_id"]

        result = {}
        def run_patch():
            result["res"] = submit_patch(
                client, document_id, patch_pixels(112, 4, 4), x=4, y=4, base_version=1
            )

        worker = threading.Thread(target=run_patch)
        worker.start()
        time.sleep(0.25)  # the patch is now inside the artificial compute delay

        mid_doc = client.get(f"/api/documents/{document_id}").json()
        assert mid_doc["version"] == 1
        mid_mask = client.get(f"/api/documents/{document_id}/mask.png")
        assert mid_mask.status_code == 200
        assert mid_mask.headers["x-mask-digest"] == body["digest"]

        worker.join(timeout=10)
        assert result["res"].status_code == 200, result["res"].text
        assert client.get(f"/api/documents/{document_id}").json()["version"] == 2


def test_state_reports_documents(app):
    _, client = app
    body = inspect(client, seed=113)
    state = client.get("/api/state").json()
    assert state["documents"]["count"] == 1
    assert state["documents"]["documents"][0]["document_id"] == body["document_id"]
    assert any(
        e["kind"] == "document_created" for e in state["document_events"]
    )

    submit_patch(client, body["document_id"], patch_pixels(114, 3, 3), 1, 1, 1)
    events = client.get("/api/state").json()["document_events"]
    assert any(e["kind"] == "patch_applied" for e in events)
