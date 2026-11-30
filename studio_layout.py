"""Framing and soft shadow for Shoe Photo Studio.

Framing: the shoe is placed in the square canvas with the same clear margin on
every side (the longer side of the shoe sets the margin, the other side is
centred). The shoe is never enlarged, so the sole can never touch the edge.

Soft shadow: an optional soft grey shadow is drawn on the BACKGROUND under the
sole so the shoe does not look like it is floating. It is drawn before the
shoe is placed on top, so every fully visible shoe pixel stays exactly the
original photo pixel. Only the background is changed.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Alpha at or above this counts when measuring where the shoe is. Fainter
# see-through haze is not allowed to push the framing off centre.
FRAME_ALPHA = 32


def shoe_box(alpha: np.ndarray, level: int = FRAME_ALPHA):
    """(left, top, right, bottom) of the shoe, or None. Low-memory row/column scan."""
    vis = alpha >= level
    rows = np.flatnonzero(vis.any(axis=1))
    cols = np.flatnonzero(vis.any(axis=0))
    if rows.size == 0:
        return None
    pad = 2  # keep the last soft edge pixels
    h, w = alpha.shape
    return (max(0, int(cols[0]) - pad), max(0, int(rows[0]) - pad),
            min(w, int(cols[-1]) + 1 + pad), min(h, int(rows[-1]) + 1 + pad))


def frame_cutout(full_rgb: np.ndarray, alpha: np.ndarray, output_size: int, padding_percent: int):
    """Return (RGBA canvas, bounds). Original RGB pixels, never enlarged."""
    box = shoe_box(alpha)
    if box is None:
        raise ValueError("The model did not detect a foreground object.")
    left, top, right, bottom = box
    a = alpha[top:bottom, left:right].copy()
    a[a < 8] = 0  # same invisible-pixel cut as before
    rgba = np.dstack((full_rgb[top:bottom, left:right], a)).astype(np.uint8)
    cutout = Image.fromarray(rgba, mode="RGBA")
    del rgba
    margin = int(round(output_size * padding_percent / 100.0))
    usable = max(output_size // 2, output_size - 2 * margin)
    scale = min(1.0, usable / max(cutout.size))
    if scale < 1.0:
        cutout = cutout.resize((max(1, round(cutout.width * scale)), max(1, round(cutout.height * scale))),
                               Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (output_size, output_size), (0, 0, 0, 0))
    x = (output_size - cutout.width) // 2
    y = (output_size - cutout.height) // 2
    canvas.alpha_composite(cutout, (x, y))
    return canvas, box


def shadow_alpha(canvas: Image.Image) -> np.ndarray | None:
    """Soft shadow strength (0..1, float32) for the background under the sole."""
    a = np.asarray(canvas.getchannel("A"))
    box = shoe_box(a, 128)
    if box is None:
        return None
    left, top, right, bottom = box
    W, H = canvas.size
    bw, bh = right - left, bottom - top
    # 1) wide soft pool under the whole shoe
    pool = Image.new("L", (W, H), 0)
    eh = max(6, int(0.06 * bh))
    cx = (left + right) / 2
    ImageDraw.Draw(pool).ellipse((cx - 0.47 * bw, bottom - 0.6 * eh, cx + 0.47 * bw, bottom + 0.6 * eh), fill=255)
    pool = pool.filter(ImageFilter.GaussianBlur(max(4, eh * 0.9)))
    # 2) tight contact shadow right where the sole meets the ground: the lowest
    #    part of the shoe outline, moved down a little and blurred
    solid = Image.fromarray(((a >= 128) * 255).astype(np.uint8))
    shift = max(2, int(0.008 * bh))
    low = Image.new("L", (W, H), 0)
    low.paste(solid, (0, shift))
    band_top = bottom - max(4, int(0.12 * bh))
    low_np = np.asarray(low).copy()
    low_np[:band_top, :] = 0
    contact = Image.fromarray(low_np).filter(ImageFilter.GaussianBlur(max(2, shift * 2)))
    s = np.maximum(np.asarray(pool, np.float32) / 255.0 * 0.30,
                   np.asarray(contact, np.float32) / 255.0 * 0.45)
    return s


def compose(canvas: Image.Image, bg_rgb, soft_shadow: bool = False) -> Image.Image:
    """Flatten the cut-out onto a flat background, with an optional soft shadow.

    The shadow only darkens background pixels; the shoe is pasted on top with
    its own alpha, so fully visible shoe pixels are unchanged.
    """
    canvas = canvas.convert("RGBA")
    bg = np.empty((canvas.height, canvas.width, 3), np.float32)
    bg[:] = np.array(bg_rgb, np.float32)
    if soft_shadow:
        s = shadow_alpha(canvas)
        if s is not None:
            bg *= (1.0 - 0.55 * s)[..., None]
    base = Image.fromarray(np.clip(bg + 0.5, 0, 255).astype(np.uint8), "RGB")
    base.paste(canvas, mask=canvas.getchannel("A"))
    return base
