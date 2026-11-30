"""Background intelligence for Shoe Photo Studio.

Reads the original photograph and the model's alpha mask, and works out:
- the shoe's dominant colour (and how much of it is near-white, e.g. white soles),
- whether the shoe's edges blend into the ORIGINAL photo background
  (a hint that background removal may be less reliable for that photo),
- which neutral output background gives the shoe's edges the most contrast.

This module only measures pixels. It never changes shoe pixels: compositing
onto a background is a plain alpha blend, so every fully opaque shoe pixel in
the output is exactly the original pixel.

Only numpy and Pillow are used, so no new dependencies are needed.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

# Output backgrounds offered to the user.
WHITE = (255, 255, 255)
LIGHT_GREY = (235, 235, 235)

# Candidates Smart Contrast can choose from, lightest first. The lightest
# candidate that keeps the shoe's edges clearly visible wins, so most shoes
# stay on white and only shoes that would blend get a darker neutral.
SMART_CANDIDATES = [
    ("White", WHITE),
    ("Light Grey", LIGHT_GREY),
    ("Mid Grey", (200, 200, 200)),
    ("Charcoal", (58, 58, 58)),
]

# CIE76 colour difference below which two colours are treated as blending.
# ~10-12 is a visible but weak difference; below it edges start to disappear.
BLEND_DELTA_E = 12.0
# Share of edge pixels allowed to blend before a background is rejected.
MAX_BLEND_SHARE = 0.05
# Share of edge pixels that blend with the original background before we warn.
ORIGINAL_BG_WARN_SHARE = 0.15

ANALYSIS_MAX_SIDE = 800  # analysis runs on a downscaled copy for speed
EDGE_SAMPLE_LIMIT = 6000  # edge pixels kept per photo for group decisions


# ---------------------------------------------------------------- colour maths

def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255, shape (..., 3)) to CIE L*a*b* (D65)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    lin = _srgb_to_linear(rgb)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    eps = 216 / 24389
    kappa = 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    return np.sqrt(((np.asarray(lab1) - np.asarray(lab2)) ** 2).sum(axis=-1))


def colour_name(rgb) -> str:
    """Plain-English name for a colour, good enough for a product label."""
    L, a, b = rgb_to_lab(np.array(rgb, dtype=np.float64))
    chroma = float(np.hypot(a, b))
    hue = float(np.degrees(np.arctan2(b, a)) % 360)
    if chroma < 10:
        if L >= 88:
            return "White"
        if L >= 70:
            return "Light grey"
        if L >= 40:
            return "Grey"
        if L >= 20:
            return "Dark grey"
        return "Black"
    if L < 12 and chroma < 25:
        return "Black"
    # CIE Lab hue angles: red ~25-45, orange ~55-70, yellow ~85-100,
    # green ~130-160, teal ~190-220, blue ~260-310, purple ~310-340.
    # Warm hues that are dark or muted read as browns / tans / beiges.
    if 30 <= hue < 95 and (chroma < 30 or (L < 50 and chroma < 55)):
        if L >= 72:
            return "Beige"
        if L >= 48:
            return "Tan"
        return "Brown"
    if hue >= 345 or hue < 50:
        return "Pink" if L > 70 else "Red"
    if hue < 75:
        return "Orange"
    if hue < 110:
        return "Yellow"
    if hue < 175:
        return "Green"
    if hue < 235:
        return "Teal"
    if hue < 310:
        return "Navy" if L < 30 else "Blue"
    if hue < 345:
        return "Purple" if L < 65 else "Pink"
    return "Pink"


def hex_colour(rgb) -> str:
    r, g, b = (int(round(v)) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------------------------------------------------------------- masks

def _downscale(src_rgb: np.ndarray, alpha: np.ndarray):
    h, w = alpha.shape
    scale = min(1.0, ANALYSIS_MAX_SIDE / max(h, w))
    if scale >= 1.0:
        return src_rgb, alpha, 1.0
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small_rgb = np.array(Image.fromarray(src_rgb).resize(size, Image.Resampling.BILINEAR))
    small_a = np.array(Image.fromarray(alpha).resize(size, Image.Resampling.BILINEAR))
    return small_rgb, small_a, scale


def _morph(mask: np.ndarray, size: int, grow: bool) -> np.ndarray:
    img = Image.fromarray((mask * 255).astype(np.uint8))
    filt = ImageFilter.MaxFilter(size) if grow else ImageFilter.MinFilter(size)
    return np.array(img.filter(filt)) > 127


def _kmeans_dominant(lab: np.ndarray, rgb: np.ndarray, k: int = 3, iters: int = 12):
    """Tiny deterministic k-means. Returns clusters sorted by size."""
    n = len(lab)
    if n == 0:
        return []
    k = min(k, n)
    # Deterministic init: spread across lightness.
    order = np.argsort(lab[:, 0])
    centres = lab[order[np.linspace(0, n - 1, k).astype(int)]].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = ((lab[:, None, :] - centres[None, :, :]) ** 2).sum(axis=-1)
        labels = d.argmin(axis=1)
        for j in range(k):
            members = lab[labels == j]
            if len(members):
                centres[j] = members.mean(axis=0)
    clusters = []
    for j in range(k):
        sel = labels == j
        if sel.any():
            clusters.append({
                "share": float(sel.mean()),
                "rgb": tuple(float(v) for v in np.median(rgb[sel], axis=0)),
            })
    clusters.sort(key=lambda c: c["share"], reverse=True)
    return clusters


# ---------------------------------------------------------------- analysis

def analyse_shoe(src_rgb: np.ndarray, alpha: np.ndarray) -> dict:
    """Measure the shoe and its original background. Never modifies inputs."""
    rgb, a, _ = _downscale(np.asarray(src_rgb, dtype=np.uint8), np.asarray(alpha, dtype=np.uint8))
    shoe = a >= 128
    if not shoe.any():
        raise ValueError("No shoe pixels to analyse.")

    short_side = min(a.shape)
    band = max(3, (short_side // 150) | 1)  # odd filter size, ~0.7% of image
    # Edge band = confidently-shoe pixels along the silhouette. Semi-transparent
    # pixels are skipped because their colour is mixed with the old background.
    solid = a >= 200
    inner = _morph(solid, band, grow=False)
    edge = solid & ~inner
    if edge.sum() < 20:
        edge = shoe
    outer = _morph(shoe, band * 3, grow=True) & ~_morph(shoe, band, grow=True) & (a <= 8)

    rng = np.random.default_rng(0)

    def sample(mask, limit):
        idx = np.flatnonzero(mask.ravel())
        if len(idx) > limit:
            idx = rng.choice(idx, limit, replace=False)
        return rgb.reshape(-1, 3)[idx].astype(np.float64)

    body_rgb = sample(a >= 250, 20000)
    if len(body_rgb) == 0:
        body_rgb = sample(shoe, 20000)
    body_lab = rgb_to_lab(body_rgb)
    edge_rgb = sample(edge, EDGE_SAMPLE_LIMIT)
    edge_lab = rgb_to_lab(edge_rgb)

    clusters = _kmeans_dominant(body_lab, body_rgb)
    dominant = clusters[0]["rgb"]
    for c in clusters:
        c["name"] = colour_name(c["rgb"])
        c["hex"] = hex_colour(c["rgb"])

    near_white_share = float(((body_lab[:, 0] >= 88) & (np.hypot(body_lab[:, 1], body_lab[:, 2]) < 12)).mean())

    # Blend with the ORIGINAL background: compare shoe edge pixels with the
    # background immediately around the shoe.
    original_bg = None
    original_blend_share = None
    similar_colour_share = 0.0
    if outer.sum() >= 20:
        bg_rgb = sample(outer, 6000)
        bg_med = np.median(bg_rgb, axis=0)
        original_bg = tuple(float(v) for v in bg_med)
        bg_lab = rgb_to_lab(bg_med)
        original_blend_share = float((delta_e(edge_lab, bg_lab) < BLEND_DELTA_E).mean())
        # The mask's own edge can miss a blend when the model has already cut
        # into the shoe (e.g. a white upper lost on a white backdrop). So also
        # flag any major shoe colour that is close to the original background.
        # Compare with both the ring around the shoe and the backdrop at the
        # photo's border (the ring can be mostly shadow).
        border = np.zeros_like(shoe)
        bw = max(2, short_side // 30)
        border[:bw, :] = border[-bw:, :] = True
        border[:, :bw] = border[:, -bw:] = True
        refs = [bg_lab]
        if (border & (a <= 8)).sum() >= 20:
            refs.append(rgb_to_lab(np.median(sample(border & (a <= 8), 6000), axis=0)))
        for c in clusters:
            c_lab = rgb_to_lab(np.array(c["rgb"]))
            c["delta_e_to_original_bg"] = float(min(delta_e(c_lab, r) for r in refs))
        similar_colour_share = sum(c["share"] for c in clusters if c["delta_e_to_original_bg"] < BLEND_DELTA_E)

    return {
        "dominant_rgb": dominant,
        "dominant_hex": hex_colour(dominant),
        "dominant_name": colour_name(dominant),
        "palette": clusters,
        "near_white_share": near_white_share,
        "original_bg_rgb": original_bg,
        "original_bg_blend_share": original_blend_share,
        "original_bg_similar_colour_share": float(similar_colour_share),
        "blends_with_original_bg": (original_blend_share is not None
                                    and (original_blend_share > ORIGINAL_BG_WARN_SHARE
                                         or similar_colour_share > ORIGINAL_BG_WARN_SHARE)),
        "edge_lab": edge_lab.astype(np.float32),
    }


def blend_share(edge_lab: np.ndarray, bg_rgb) -> float:
    """Share of shoe-edge pixels that would blend into a given background."""
    if edge_lab is None or len(edge_lab) == 0:
        return 0.0
    return float((delta_e(edge_lab, rgb_to_lab(np.array(bg_rgb, dtype=np.float64))) < BLEND_DELTA_E).mean())


def choose_smart_background(analyses: list[dict]) -> dict:
    """Pick one neutral background for a set of photos (one shoe's photos).

    One choice per shoe keeps a product's photographs consistent.
    """
    edges = [a["edge_lab"] for a in analyses if a and a.get("edge_lab") is not None and len(a["edge_lab"])]
    edge_lab = np.concatenate(edges) if edges else np.zeros((0, 3))
    scores = [(name, rgb, blend_share(edge_lab, rgb)) for name, rgb in SMART_CANDIDATES]
    for name, rgb, share in scores:
        if share <= MAX_BLEND_SHARE:
            chosen = (name, rgb, share)
            break
    else:
        chosen = min(scores, key=lambda s: s[2])
    name, rgb, share = chosen
    white_share = scores[0][2]
    if name == "White":
        reason = "Shoe edges stand out clearly on white."
    else:
        reason = (f"{white_share:.0%} of the shoe's edge would blend into white; "
                  f"{name.lower()} keeps the edge visible.")
    if share > MAX_BLEND_SHARE:
        reason += f" Even the best option leaves {share:.0%} of the edge low-contrast, so check this shoe closely."
    return {
        "name": name,
        "rgb": rgb,
        "blend_share": share,
        "low_contrast": share > MAX_BLEND_SHARE,
        "reason": reason,
        "scores": {n: s for n, _, s in scores},
    }


def compose_on_background(rgba: Image.Image, bg_rgb) -> Image.Image:
    """Alpha-composite the cut-out onto a flat colour. Opaque shoe pixels are unchanged."""
    rgba = rgba.convert("RGBA")
    canvas = Image.new("RGB", rgba.size, tuple(int(v) for v in bg_rgb))
    canvas.paste(rgba, mask=rgba.getchannel("A"))
    return canvas
