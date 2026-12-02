"""Deterministic fixed-weight defect model.

The weights are a fixed 3x3 difference stencil plus a threshold.  Nothing is
trained or persisted; identical pixels always yield identical masks.

The convolution is exposed as :func:`convolve_response` (full map) and
:func:`convolve_response_region` (a rectangular slice of the same map) so a
retake patch can recompute only the affected neighbourhood.  Both share one
code path, and the arithmetic is exact int32, so a region slice is
bit-identical to the corresponding slice of the full map.
"""

from __future__ import annotations

import numpy as np

# Fixed weights: high-pass response (centre minus the 8 neighbours).
KERNEL = np.array(
    [
        [-1, -1, -1],
        [-1, 8, -1],
        [-1, -1, -1],
    ],
    dtype=np.int32,
)

# A pixel is defective when its response exceeds mean + THRESHOLD_SIGMAS * std.
THRESHOLD_SIGMAS = 2.0
# Absolute floor so flat images do not light up from quantization noise.
MIN_ABSOLUTE_RESPONSE = 24.0


def convolve_response_region(
    pixels: np.ndarray, y0: int, y1: int, x0: int, x1: int
) -> np.ndarray:
    """3x3 correlation restricted to ``[y0:y1, x0:x1]`` with replicated edges.

    The result is exactly ``convolve_response(pixels)[y0:y1, x0:x1]``: the
    shifts are slices of the same edge-padded buffer and the accumulation is
    exact int32 arithmetic, so partial recomputation never drifts from a
    full re-run.
    """
    height, width = pixels.shape
    if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
        raise ValueError(
            f"region [{y0}:{y1}, {x0}:{x1}] is outside a {width}x{height} image"
        )
    padded = np.pad(pixels, 1, mode="edge")
    rows = y1 - y0
    cols = x1 - x0
    out = np.zeros((rows, cols), dtype=np.int32)
    for dy in range(3):
        for dx in range(3):
            weight = int(KERNEL[dy, dx])
            if weight == 0:
                continue
            out += (
                weight
                * padded[y0 + dy : y0 + dy + rows, x0 + dx : x0 + dx + cols].astype(
                    np.int32
                )
            )
    return out


def convolve_response(pixels: np.ndarray) -> np.ndarray:
    """Full 3x3 high-pass response map (replicated edges, int32)."""
    height, width = pixels.shape
    return convolve_response_region(pixels, 0, height, 0, width)


def mask_from_response(response: np.ndarray) -> tuple[np.ndarray, dict]:
    """Threshold a response map into a mask (0 = clean, 255 = defective).

    The threshold is a *global* statistic of the whole response map, so it
    must be recomputed from the full map whenever any region changes.
    """
    response_f = response.astype(np.float64)
    mean = float(response_f.mean())
    std = float(response_f.std())
    threshold = mean + THRESHOLD_SIGMAS * std
    if threshold < MIN_ABSOLUTE_RESPONSE:
        threshold = MIN_ABSOLUTE_RESPONSE

    mask = (response_f > threshold).astype(np.uint8) * 255
    stats = {
        "threshold": round(threshold, 3),
        "mask_mean_response": round(mean, 3),
        "mask_std_response": round(std, 3),
        "defect_pixels": int(np.count_nonzero(mask)),
        "defect_ratio": round(float(np.count_nonzero(mask)) / mask.size, 6),
    }
    return mask, stats


def infer(pixels: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return (mask, stats).  mask is uint8 with 0 = clean, 255 = defective."""
    if pixels.dtype != np.uint8 or pixels.ndim != 2:
        raise ValueError("model expects a 2-D uint8 array")
    return mask_from_response(convolve_response(pixels))
