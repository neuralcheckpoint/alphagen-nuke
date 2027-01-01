"""Clean foreground edge colour estimation for premultiplied/semi-transparent mattes."""

import numpy as np
from scipy import ndimage


def _disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y) <= radius * radius


def clean_edge_colour(rgb, alpha, *, is_float=True):
    """Replace background colour contamination on the outer edge band of ``alpha``.

    Solid interior pixels stay bit-identical to ``rgb`` (preserving linear HDR values
    above 1.0 when ``is_float=True``), and ``alpha`` is never modified.
    """
    rgb_f = np.asarray(rgb, dtype=np.float32)
    alpha_f = np.asarray(alpha, dtype=np.float32)
    if rgb_f.ndim != 3 or rgb_f.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    if alpha_f.shape != rgb_f.shape[:2]:
        raise ValueError("alpha shape must match rgb height and width")

    height = rgb_f.shape[0]
    solid = ndimage.binary_erosion(alpha_f > 0.92, structure=_disk(2))
    if not solid.any():
        solid = alpha_f > 0.5
    if not solid.any():
        return rgb_f.copy()

    bg_radius = max(6, round(0.012 * height))
    near_bg = ndimage.binary_dilation(alpha_f < 0.05, structure=_disk(bg_radius))
    band = near_bg & (alpha_f > 0.005) & ~solid
    if not band.any():
        return rgb_f.copy()

    _dist, (rows, cols) = ndimage.distance_transform_edt(~solid, return_indices=True)
    pulled = rgb_f[rows, cols]

    # Smooth the nearest-neighbour colour pull to avoid Voronoi seams across the edge band.
    smooth = np.empty_like(pulled)
    for c in range(3):
        smooth[..., c] = ndimage.gaussian_filter(pulled[..., c], sigma=2.0)

    # Preserve plate luminance micro-detail, clamped to the local solid-core luminance range.
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    pulled_luma = np.tensordot(pulled, weights, axes=([-1], [0]))
    smooth_luma = np.tensordot(smooth, weights, axes=([-1], [0]))
    plate_luma = np.tensordot(rgb_f, weights, axes=([-1], [0]))

    local_min = ndimage.minimum_filter(pulled_luma, size=5)
    local_max = ndimage.maximum_filter(pulled_luma, size=5)
    target_luma = np.clip(plate_luma, local_min, local_max)

    safe_luma = np.maximum(smooth_luma, 1e-4)
    ratio = np.clip(target_luma / safe_luma, 0.25, 4.0)
    cleaned = np.where(
        smooth_luma[..., None] >= 1e-4,
        smooth * ratio[..., None],
        smooth + (target_luma - smooth_luma)[..., None],
    )
    if not is_float:
        cleaned = np.clip(cleaned, 0.0, 1.0)

    # Soft blend across the edge band; zero outside the band so solid interior is untouched.
    blend = np.clip((0.92 - alpha_f) / 0.92, 0.0, 1.0)
    blend = np.where(band, blend, 0.0)
    out = rgb_f.copy()
    mask_idx = band
    b = blend[mask_idx, None]
    out[mask_idx] = rgb_f[mask_idx] * (1.0 - b) + cleaned[mask_idx] * b
    return out
