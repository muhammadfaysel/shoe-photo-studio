"""
Shoe-detail protection and detection for Shoe Photo Studio.

What this module does
---------------------
It sits between the background-removal model (U^2-Net via rembg) and the
final cutout. It receives the ORIGINAL photo pixels and the model's alpha mask,
and returns:

  1. a protected alpha mask, and
  2. a per-image DetailReport listing everything that looks risky.

Hard rule: this module NEVER changes, paints, blurs, inpaints or invents RGB
shoe pixels. The only thing it may change is the alpha (visibility) mask, and
only in two evidence-based ways:

  * make original pixels visible again when they clearly differ from the
    studio background and are attached to / enclosed by the shoe
    (e.g. a white sole the model faded out on a grey backdrop, or a hole the
    model punched in the upper), and
  * hide tiny specks that are detached from the shoe AND match the
    background colour.

Anything uncertain is left as the model produced it and reported with
severity "review", so the photo cannot be auto-approved.

Only numpy, Pillow and scipy are needed; scipy is already installed with rembg.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

REVIEW = "review"
INFO = "info"

# Flag codes (stable strings, safe to use in CSVs and in QC logic)
NO_FOREGROUND = "NO_FOREGROUND"
FOREGROUND_TOO_SMALL = "FOREGROUND_TOO_SMALL"
FOREGROUND_TOO_LARGE = "FOREGROUND_TOO_LARGE"
POSSIBLE_REMOVED_PART = "POSSIBLE_REMOVED_PART"
RESTORED_DROPPED_PIXELS = "RESTORED_DROPPED_PIXELS"
INTERIOR_HOLE_RESTORED = "INTERIOR_HOLE_RESTORED"
SEMI_TRANSPARENT_SHOE = "SEMI_TRANSPARENT_SHOE"
LOW_CONTRAST_OUTLINE = "LOW_CONTRAST_OUTLINE"
WHITE_SOLE_LOW_CONTRAST = "WHITE_SOLE_LOW_CONTRAST"
BACKGROUND_FRAGMENT = "BACKGROUND_FRAGMENT"
DETACHED_OBJECT = "DETACHED_OBJECT"
SPECKS_REMOVED = "SPECKS_REMOVED"
ATTACHED_BACKGROUND = "ATTACHED_BACKGROUND"
SHADOW_INCLUDED = "SHADOW_INCLUDED"
TOUCHES_FRAME = "TOUCHES_FRAME"
BUSY_BACKGROUND = "BUSY_BACKGROUND"
DARK_TRIM_RESTORED = "DARK_TRIM_RESTORED"
SOLE_RESCUED = "SOLE_RESCUED"
SOLE_EDGE_REFINED = "SOLE_EDGE_REFINED"


@dataclass
class Flag:
    code: str
    severity: str          # "review" or "info"
    message: str
    pixels: int = 0
    bbox: Optional[tuple] = None   # (left, top, right, bottom) in source coords


@dataclass
class DetailReport:
    status_hint: str = "PASS"      # PASS / REVIEW / FAILED (a hint for the QC step)
    flags: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def add(self, code, severity, message, pixels=0, bbox=None):
        self.flags.append(Flag(code, severity, message, int(pixels), bbox))

    @property
    def review_flags(self):
        return [f for f in self.flags if f.severity == REVIEW]

    def summary(self) -> str:
        if not self.flags:
            return "No detail issues detected (visual check still required)."
        return "; ".join(f.message for f in self.flags)

    def codes(self) -> str:
        return ";".join(f.code for f in self.flags)

    def to_dict(self):
        return asdict(self)


@dataclass
class GuardSettings:
    restore_dropped: bool = True       # re-show clearly-shoe original pixels the model hid
    remove_bg_specks: bool = True      # hide tiny detached background-coloured specks
    restore_dark_trim: bool = False    # (pixel-only version; off: it cannot tell rubber from shadow) re-show a black outsole strip / design the model cut off a pale sole
    rescue_sole: bool = True           # re-show white/pale sole pixels and second-model sole pixels joined to the shoe
    refine_sole_edge: bool = True      # re-trace the whole sole zone (dark outsole kept, smears removed)
    alpha_on: int = 128                # alpha >= this counts as "shoe" for analysis
    min_contrast: float = 6.0          # minimum colour difference (Delta E) that counts as distinct
    review_area_frac: float = 0.002    # region >= 0.2% of shoe area is worth a review flag
    low_contrast_outline_frac: float = 0.15


# ----------------------------------------------------------------------------
# Colour helpers
# ----------------------------------------------------------------------------

def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = c @ m.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    eps = 216 / 24389
    k = 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (k * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _fit_background(lab: np.ndarray, bg_mask: np.ndarray) -> np.ndarray:
    """Smooth per-pixel background estimate (quadratic surface per Lab channel).

    Handles lighting gradients / vignetting on a studio sweep. Uses only pixels
    the model already called background, away from the shoe.
    """
    h, w, _ = lab.shape
    ys, xs = np.nonzero(bg_mask)
    if len(ys) < 50:
        med = np.median(lab.reshape(-1, 3), axis=0)
        return np.broadcast_to(med, lab.shape).copy()
    if len(ys) > 40000:
        sel = np.random.default_rng(0).choice(len(ys), 40000, replace=False)
        ys, xs = ys[sel], xs[sel]
    yn, xn = ys / h - 0.5, xs / w - 0.5
    A = np.stack([np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn], axis=1)
    vals = lab[ys, xs]
    coef = np.zeros((6, 3), dtype=np.float64)
    for ch in range(3):
        v = vals[:, ch]
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        # one robust re-fit, dropping the worst 10% residuals
        r = np.abs(A @ c - v)
        keep = r <= np.percentile(r, 90)
        if keep.sum() > 20:
            c, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
        coef[:, ch] = c
    # Evaluate the surface without building a full-size (H x W x 6) float64 basis:
    # identical values, far less memory on large camera photos.
    yv = (np.arange(h, dtype=np.float64) / h - 0.5)[:, None]
    xv = (np.arange(w, dtype=np.float64) / w - 0.5)[None, :]
    out = np.empty((h, w, 3), dtype=np.float32)
    for ch in range(3):
        c = coef[:, ch]
        out[..., ch] = c[0] + c[1] * xv + c[2] * yv + c[3] * xv * xv + c[4] * yv * yv + c[5] * xv * yv
    return out


# ----------------------------------------------------------------------------
# Mask helpers
# ----------------------------------------------------------------------------

def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def _dilate_disk(mask: np.ndarray, r) -> np.ndarray:
    """Same result as ndi.binary_dilation(mask, structure=_disk(r)), but its cost
    does not grow with the radius (large photos need large radii)."""
    r = max(1, int(r))
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return ndi.distance_transform_edt(~mask) <= r


def _erode_disk(mask: np.ndarray, r) -> np.ndarray:
    """Same result as ndi.binary_erosion(mask, structure=_disk(r)) (outside the
    photo counts as background), with a cost that does not grow with the radius."""
    r = max(1, int(r))
    padded = np.pad(mask, 1, constant_values=False)
    return (ndi.distance_transform_edt(padded) > r)[1:-1, 1:-1]


def _bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _components(mask: np.ndarray):
    lab, n = ndi.label(mask, structure=np.ones((3, 3), bool))
    if n == 0:
        return lab, n, np.array([], dtype=np.int64)
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)).astype(np.int64)
    return lab, n, sizes


# ----------------------------------------------------------------------------
# Dark sole trim (black outsole edge / stripe on a white sole)
# ----------------------------------------------------------------------------

def _dark_trim_second_opinion(L: np.ndarray, alpha: np.ndarray, second: np.ndarray,
                              alpha_on: int, diag: float):
    """Dark sole trim confirmed by a second model.

    On real photos the dark shadow under a shoe looks almost the same as a black
    rubber strip, so darkness alone is not enough evidence. A pixel is
    re-shown only when ALL of these hold:
      * the main model removed it, but the second model (ISNet, which keeps fine
        dark detail far better) says it is shoe;
      * it is dark (black / dark rubber or design);
      * it lies in a thin band just outside the main outline, in the lower half
        of the shoe, and is joined to the shoe.
    The visibility used is the second model's own soft alpha, so the edge is
    the photo's real edge. RGB pixels are never touched.
    """
    fg = alpha >= alpha_on
    empty = np.zeros_like(fg)
    if not fg.any() or second.shape != alpha.shape:
        return empty, np.zeros_like(alpha)
    bb = _bbox(fg)
    h = alpha.shape[0]
    w_max = max(4.0, 0.02 * diag)
    dist = ndi.distance_transform_edt(~fg)
    zone = np.zeros_like(fg)
    zone[bb[1] + int(0.5 * (bb[3] - bb[1])):min(h, bb[3] + int(w_max) + 2), :] = True
    band = (dist > 0) & (dist <= w_max) & zone
    cand = band & (second >= alpha_on) & ~fg & (ndi.uniform_filter(L, 3) < 45)
    touching = _dilate_disk(fg, 1.5)
    cl, cn, csz = _components(cand)
    keep = np.zeros_like(fg)
    for i in range(cn):
        if csz[i] < 6:
            continue
        region = cl == i + 1
        if (region & touching).any():
            keep |= region
    if not keep.any():
        return empty, np.zeros_like(alpha)
    # soft outer edge: the second model's partial alpha right around the strip
    rim = _dilate_disk(keep, 2) & band & (second > alpha) & ~keep
    region = keep | rim
    out = np.zeros_like(alpha)
    out[region] = second[region]
    out[region] = np.maximum(out[region], alpha[region])
    return keep, out


# ----------------------------------------------------------------------------
# Sole rescue (white / pale sole the main model cut away)
# ----------------------------------------------------------------------------

def _sole_rescue(lab: np.ndarray, shadow_like: np.ndarray, alpha: np.ndarray,
                 model_alpha: np.ndarray, second: Optional[np.ndarray], alpha_on: int, diag: float):
    """Re-show sole pixels the main model removed. Original pixels only.

    Two kinds of evidence, both limited to the lower part of the shoe (the sole
    zone), to a band next to the shoe, and to pieces JOINED to the shoe:
      * second-model check: the second model (ISNet) says the pixel is shoe and
        the pixel looks different from the backdrop around it (the sole region
        is the union of both models);
      * white-sole rescue: the pixel is white / cream, clearly paler than the
        backdrop around it, and at least one model half-saw it.
    A piece is rejected when, as a whole, it looks like the backdrop or like a
    cast shadow, or when it is suspiciously large. The visibility used is the
    second model's own soft alpha (real edge) or full for clear pale sole
    pixels. RGB pixels are never changed.

    Returns (mask of re-shown pixels, uint8 alpha for them).
    """
    h, w = alpha.shape
    fg = alpha >= alpha_on
    empty = np.zeros_like(fg)
    if not fg.any():
        return empty, np.zeros_like(alpha)
    comp, n, sizes = _components(fg)
    main = np.isin(comp, [i + 1 for i, sz in enumerate(sizes) if sz >= 0.10 * sizes.max()])
    bb = _bbox(main)
    shoe_area = int(main.sum())
    reach = max(6.0, 0.06 * diag)
    dist = ndi.distance_transform_edt(~main)
    zone = np.zeros_like(fg)
    # Sole zone: lower part of the shoe (the shoe-tree spring makes the box taller,
    # so a generous 40% is still only the sole and lower edge of the upper).
    y0 = bb[1] + int(0.60 * (bb[3] - bb[1]))
    zone[y0:min(h, int(bb[3] + reach) + 1),
         max(0, int(bb[0] - reach)):min(w, int(bb[2] + reach) + 1)] = True
    # Gaps enclosed by the shoe (between laces, inside a heel loop) are not sole:
    # they are handled by the hole check. Only the outside edge is rescued here.
    enclosed = ndi.binary_fill_holes(main)
    near = (dist > 0) & (dist <= reach) & zone & (alpha < alpha_on) & ~enclosed
    if not near.any():
        return empty, np.zeros_like(alpha)

    sec = second if (second is not None and second.shape == alpha.shape) else np.zeros_like(alpha)
    # Backdrop right around the sole: a ring further out that neither model kept.
    ring = (dist > reach) & (dist <= 2.5 * reach) & (alpha < 16) & (sec < 16)
    ring_zone = np.zeros_like(fg)
    ring_zone[y0:, :] = True
    ring &= ring_zone
    if ring.sum() < 50:
        ring = (dist > reach) & (alpha < 16)
    if ring.sum() < 50:
        return empty, np.zeros_like(alpha)
    ref = np.median(lab[ring], axis=0)
    d = np.sqrt(((lab - ref) ** 2).sum(-1))
    L = lab[..., 0]
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)

    second_says = sec >= alpha_on
    some_model = np.maximum(model_alpha, sec) >= 24
    pale = (L >= 66) & (chroma <= 24) & (L - ref[0] >= 5)
    distinct = d >= 10
    cand = near & ~shadow_like & distinct & (second_says | (pale & some_model))

    touching = _dilate_disk(main, 1.5)
    cl, cn, csz = _components(cand)
    keep = np.zeros_like(fg)
    for i in range(cn):
        if csz[i] < 15 or csz[i] > 0.25 * shoe_area:
            continue
        region = cl == i + 1
        if not (region & touching).any():
            continue
        # A real cut-off sole piece reaches beyond the normal soft edge; a 1-2 px
        # rim along the outline is just the models disagreeing about the edge.
        if int((region & (dist >= 3)).sum()) < 12:
            continue
        if float(np.median(d[region])) < 12:      # as a whole it looks like backdrop
            continue
        if float(shadow_like[region].mean()) > 0.3:
            continue
        keep |= region
    if not keep.any():
        return empty, np.zeros_like(alpha)
    # Pieces joined to the shoe only through another rescued piece also count.
    joined = ndi.label(keep | main, structure=np.ones((3, 3), bool))[0]
    ids = np.unique(joined[main])
    keep &= np.isin(joined, ids[ids > 0])

    out = np.zeros_like(alpha)
    core = _erode_disk(keep, 1)
    out[keep] = sec[keep]
    out[keep & pale & core] = 255
    out[keep & second_says & core] = np.maximum(out[keep & second_says & core], 230)
    out[keep] = np.maximum(out[keep], alpha[keep])
    shown = keep & (out >= alpha_on)
    return shown, np.where(keep, out, 0).astype(np.uint8)


# ----------------------------------------------------------------------------
# Sole edge refine (whole outsole, clean edge, no smears)
# ----------------------------------------------------------------------------

REFINE_MAX_PIXELS = 700_000  # the sole-zone crop is solved at most this big (speed / memory)
BGCOL_MAX_L = 42.0
REFINE_ZONE_START = 0.40     # sole zone = lower 60% of the shoe (heel counter, midsole, outsole)
# A piece under the shoe that no model kept is shown only if it looks like
# solid outsole rubber in the original photo: dark, even, smooth, and joined to
# dark rubber the models did keep.
RUBBER_MAX_L = 18.0            # mean lightness (Lab L, 0-100)
RUBBER_MAX_L_STD = 10.0        # lightness spread inside the piece
RUBBER_MAX_TEXTURE = 20.0      # mean edge strength (bubble wrap / reflections are higher)
RUBBER_MIN_DARK_CONTACT = 0.5  # share of the touching kept shoe that is dark (continuous rubber)


def _sole_edge_refine(lab: np.ndarray, alpha: np.ndarray, model_alpha: np.ndarray,
                      second: Optional[np.ndarray], shadow_like: np.ndarray, alpha_on: int,
                      extra: Optional[np.ndarray] = None):
    """Re-decide the lower part of the shoe (sole zone) as one clean shape.

    Why: both models often cut a dark outsole (navy / black rubber under a white
    midsole) away, or keep it only as a blurry half-transparent smear. Pixel
    rules alone cannot tell such rubber from a dark backdrop or shadow.

    How (alpha only, original pixels only, nothing painted):
      1. Seeds "shoe": pixels either model is confident about (not shadow).
      2. Seeds "background": pixels far from anything either model kept, plus
         pixels whose colour clearly belongs to the backdrop around the sole
         (colour statistics of the backdrop vs. the confident shoe pixels).
      3. A random-walker segmentation decides every other pixel in the sole zone
         from the photo's own colour edges, so the outline follows the real
         edge of the rubber.
      4. Only pieces joined to the shoe are kept; tiny holes / bumps are
         smoothed; the edge gets a 1 px soft rim (alpha only).
    Pixels the main model was confident about are never hidden.

    Returns (zone mask or None, new alpha for the zone, re-shown mask, hidden mask).
    """
    from skimage.segmentation import random_walker

    h, w = alpha.shape
    sec = second if (second is not None and second.shape == alpha.shape) else None
    if sec is None:
        return None
    U = np.maximum(model_alpha, sec)
    if extra is not None and extra.shape == alpha.shape:
        U = np.maximum(U, extra)  # a third model's view counts as evidence only
    # "Sure" = both models agree (one confident, the other at least half sure).
    # A pixel only ONE model is confident about (typically a shadow, a table
    # reflection or bubble wrap under the sole that the main model kept) is not
    # a seed and not protected: the segmentation decides it from the photo.
    # This only applies to the bottom of the shoe (lowest 25%: under the sole,
    # at the toe and heel ends), where those leftovers appear. Higher up
    # (heel tab, laces, shoe tree) the main model's confident pixels stay shoe.
    agree = ((model_alpha >= 200) & (sec >= 64)) | ((model_alpha >= 64) & (sec >= 200))
    if not agree.any():
        return None
    ab = _bbox(agree)
    bottom_band = np.zeros_like(agree)
    bottom_band[ab[1] + int(0.75 * (ab[3] - ab[1])):, :] = True
    # The main model (BiRefNet) is reliable: its confident pixels stay protected.
    # Leftovers it is sure about are handled by the backdrop-colour check below.
    conf_main = agree | (model_alpha >= 200)
    conf = conf_main | ((sec >= 200) & ~shadow_like) | ((alpha >= 250) & (model_alpha >= 64) & ~(bottom_band & (sec < 64)))
    if not conf.any():
        return None
    comp, n, sizes = _components(conf)
    conf = np.isin(comp, [i + 1 for i, sz in enumerate(sizes) if sz >= 0.02 * sizes.max()])
    bb = _bbox(conf)
    diag = float(np.hypot(bb[2] - bb[0], bb[3] - bb[1]))
    reach = int(max(8, 0.06 * diag))
    y0 = bb[1] + int(REFINE_ZONE_START * (bb[3] - bb[1]))
    y1 = min(h, bb[3] + reach)
    x0, x1 = max(0, bb[0] - reach), min(w, bb[2] + reach)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return None
    c = (slice(y0, y1), slice(x0, x1))
    Lc, confc, Uc = lab[c], conf[c], U[c]

    # optional downscale of the crop (large photos)
    ch, cw = Lc.shape[:2]
    f = min(1.0, (REFINE_MAX_PIXELS / float(ch * cw)) ** 0.5)
    if f < 1.0:
        size = (max(8, int(cw * f)), max(8, int(ch * f)))
        def small(a, resample=Image.Resampling.BILINEAR):
            return np.asarray(Image.fromarray(a).resize(size, resample))
        Ls = np.stack([small(Lc[..., k].astype(np.float32)) for k in range(3)], -1)
        confs = small(confc.astype(np.uint8) * 255, Image.Resampling.NEAREST) > 127
        Us = small(Uc)
    else:
        Ls, confs, Us = Lc, confc, Uc

    some = Us >= 24
    if not some.any():
        return None
    dist = ndi.distance_transform_edt(~some)
    sdiag = diag * f
    far = (Us < 10) & (dist > 0.06 * sdiag)
    fg_seed = _erode_disk(confs, 2)
    if far.sum() < 50 or fg_seed.sum() < 50:
        return None

    # colour statistics: backdrop (far pixels) vs. shoe (confident pixels)
    def q(x):
        Lq = np.clip(x[..., 0] / 100 * 16, 0, 15).astype(np.int32)
        aq = np.clip((x[..., 1] + 64) / 128 * 16, 0, 15).astype(np.int32)
        bq = np.clip((x[..., 2] + 64) / 128 * 16, 0, 15).astype(np.int32)
        return Lq * 256 + aq * 16 + bq
    Q = q(Ls)
    hf = ndi.gaussian_filter(np.bincount(Q[fg_seed], minlength=4096).astype(np.float64).reshape(16, 16, 16), 0.7)
    hb = ndi.gaussian_filter(np.bincount(Q[far], minlength=4096).astype(np.float64).reshape(16, 16, 16), 0.7)
    hf /= hf.sum()
    hb /= hb.sum()
    lr = np.log(hf.ravel()[Q] + 1e-6) - np.log(hb.ravel()[Q] + 1e-6)
    lr = ndi.uniform_filter(lr, 5)

    seeds = np.zeros(Ls.shape[:2], np.int32)
    seeds[(far | ((Us < 128) & (lr < -1.5)))] = 2
    seeds[fg_seed] = 1
    feat = Ls / np.array([100.0, 60.0, 60.0], dtype=np.float32)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob = random_walker(feat, seeds, beta=130, mode="cg_j", channel_axis=-1,
                             return_full_prob=True, tol=1e-3)[0]
    if f < 1.0:
        prob = np.asarray(Image.fromarray(prob.astype(np.float32)).resize((cw, ch), Image.Resampling.BILINEAR))
        lr = np.asarray(Image.fromarray(lr.astype(np.float32)).resize((cw, ch), Image.Resampling.BILINEAR))
    fgm = prob > 0.5

    # New pixels (that neither model at least half-kept) are only accepted UNDER
    # the shoe: an outsole sits below the midsole, so the same column must have
    # confident shoe a short way above. This stops the segmentation from
    # spreading sideways into a dark backdrop (furniture, wall, shadows).
    yy = np.arange(ch)[:, None]
    last_conf = np.maximum.accumulate(np.where(confc, yy, -10 ** 6), axis=0)
    below_shoe = (yy - last_conf) <= max(6, int(0.06 * diag))
    fgm &= below_shoe | (Uc >= 128)

    # keep only what is joined to the confident shoe; smooth tiny bumps / notches
    r = max(1, int(round(0.003 * diag)))
    fgm = ndi.binary_opening(ndi.binary_closing(fgm, structure=_disk(r)), structure=_disk(r))
    fgm |= _erode_disk(confc, 1) | (conf_main[c])
    lb, nl = ndi.label(fgm, structure=np.ones((3, 3), bool))
    ids = np.unique(lb[confc & fgm])
    fgm = np.isin(lb, ids[ids > 0])
    # pin-holes (noise) are closed; real gaps between lugs stay open
    holes = ndi.binary_fill_holes(fgm) & ~fgm
    hl, hn, hs = _components(holes)
    for i in range(hn):
        if hs[i] < max(20, 0.00005 * diag * diag):
            fgm |= hl == i + 1

    # Strict rule under the sole: below the lowest pixel BOTH models agree is
    # shoe (in each column), a piece is only kept when the photo clearly shows
    # it belongs to the shoe:
    #   * at least one model faintly sees most of it (a real outsole the
    #     models cut away is still half-seen; a reflection, shadow, glass or
    #     bubble wrap is not), and
    #   * its colours look like the shoe's own colours more than like the
    #     backdrop around the sole.
    # Anything doubtful there stays background. Nothing is guessed or painted.
    agree_c = conf_main[c] if conf_main is not None else confc
    lowest = np.where(agree_c.any(axis=0), ch - 1 - np.argmax(agree_c[::-1, :], axis=0), -1)
    under = (yy > lowest[None, :]) & (lowest[None, :] >= 0)
    doubt = fgm & ~agree_c & (under | (Uc < 128))
    if doubt.any():
        lr_full = lr if lr.shape == fgm.shape else np.asarray(
            Image.fromarray(lr.astype(np.float32)).resize((cw, ch), Image.Resampling.BILINEAR))
        dl, dn, ds = _components(doubt)
        for i in range(dn):
            region = dl == i + 1
            seen = float((Uc[region] >= 8).mean())
            shoe_colour = float(np.median(lr_full[region]))
            if _STATS is not None:
                _STATS.append((int(ds[i]), round(seen, 3), round(shoe_colour, 2)))
            if ds[i] >= 15 and (seen < 0.5 or shoe_colour < 0.5):
                fgm &= ~region
        lb, nl = ndi.label(fgm, structure=np.ones((3, 3), bool))
        ids = np.unique(lb[confc & fgm])
        fgm = np.isin(lb, ids[ids > 0])

    # Solid-rubber rule: a piece that NO model kept (all below half sure) is only
    # shown when the original photo clearly shows outsole rubber there: dark,
    # even and smooth, AND continuing dark rubber the models did keep. A dark
    # strip under a white / pale sole (contact shadow, bubble wrap, glass
    # reflection) fails this and stays background. Nothing is guessed.
    unseen = fgm & ~confc & (Uc < 128) & under  # only below the sole, never inside the shoe
    if ab[3] >= h - 2:
        unseen[:] = False  # shoe cut off at the bottom of the photo: no sole bottom to check
    if unseen.any():
        Lsm = ndi.gaussian_filter(Lc[..., 0].astype(np.float32), 1.0)
        grad = np.hypot(ndi.sobel(Lsm, 0), ndi.sobel(Lsm, 1))
        ul, un, us = _components(unseen)
        for i in range(un):
            region = ul == i + 1
            # only pieces on the outer edge (under the sole); pieces enclosed by
            # the shoe are inside it (tongue, lining shadows) and are left alone
            if not (_dilate_disk(region, 2) & ~fgm).any():
                continue
            # and only at the very bottom of the shoe (lowest 20%), where a
            # shadow, reflection or bubble wrap under the sole appears
            if float(np.nonzero(region)[0].mean()) + y0 < ab[1] + 0.80 * (ab[3] - ab[1]):
                continue
            Lr = Lc[..., 0][region]
            ok = (float(Lr.mean()) < RUBBER_MAX_L and float(Lr.std()) < RUBBER_MAX_L_STD
                  and float(grad[region].mean()) < RUBBER_MAX_TEXTURE)
            if ok:
                touch = _dilate_disk(region, 3) & (Uc >= 128)
                ok = bool(touch.any()) and float((Lc[..., 0][touch] < 30).mean()) >= RUBBER_MIN_DARK_CONTACT
            if _STATS is not None and us[i] >= 300:
                _t = _dilate_disk(region, 3) & (Uc >= 128)
                _STATS.append(("rubber", int(us[i]), round(float(Lr.mean()), 1), round(float(Lr.std()), 1), round(float(grad[region].mean()), 1), round(float((Lc[..., 0][_t] < 30).mean()), 2) if _t.any() else None, ok))
            if not ok:
                fgm &= ~region
        lb, nl = ndi.label(fgm, structure=np.ones((3, 3), bool))
        ids = np.unique(lb[confc & fgm])
        fgm = np.isin(lb, ids[ids > 0])

    # Backdrop-coloured pieces at the bottom outline: even where the models
    # agree, a piece in the lowest part of the shoe whose colours belong to the
    # backdrop around the sole (bubble wrap, glass, table, cast shadow under a
    # white sole) is not shoe. It is removed when it sits on the outer edge.
    band_c = bottom_band[c]
    lr_b = lr if lr.shape == fgm.shape else np.asarray(
        Image.fromarray(lr.astype(np.float32)).resize((cw, ch), Image.Resampling.BILINEAR))
    edge_zone = fgm & ~_erode_disk(fgm, max(3, int(0.03 * diag)))
    # only dark, colourless pixels: white, cream or shaded-cream sole is never removed here
    secc_all = sec[c]; extra_c = extra[c] if (extra is not None and extra.shape == alpha.shape) else None
    bgcol = fgm & band_c & (lr_b < -0.5) & edge_zone & (Lc[..., 0] < BGCOL_MAX_L) & (np.abs(Lc[..., 2]) < 8) & (np.abs(Lc[..., 1]) < 8)
    bg_removed = np.zeros_like(fgm)
    if bgcol.any():
        bl, bn, bs = _components(bgcol)
        for i in range(bn):
            region = bl == i + 1
            if bs[i] >= 15 and float(np.median(lr_b[region])) < -1.5:
                if _STATS is not None:
                    _STATS.append(("bgcol", int(bs[i]), round(float(np.median(lr_b[region])), 2), int(np.median(Uc[region])), int(np.median(secc_all[region])), int(np.median(extra_c[region])) if extra_c is not None else -1, round(float(np.median(Lc[..., 0][region])), 1), round(float(np.median(Lc[..., 1][region])), 1), round(float(np.median(Lc[..., 2][region])), 1)))
                fgm &= ~region
                bg_removed |= region
        lb, nl = ndi.label(fgm, structure=np.ones((3, 3), bool))
        ids = np.unique(lb[confc & fgm])
        fgm = np.isin(lb, ids[ids > 0])

    soft = ndi.gaussian_filter(fgm.astype(np.float32), 0.8) * 255.0
    old = alpha[c].astype(np.float32)
    new = np.where(conf_main[c] & fgm, np.maximum(old, soft), soft)
    # the top edge of the crop blends into the untouched alpha above it
    ramp = np.clip(np.arange(ch, dtype=np.float32) / max(1.0, 0.04 * diag), 0, 1)[:, None]
    new = ramp * new + (1 - ramp) * old
    # Hiding is only for thin blurry smears. Anything the second model also
    # sees, and any large piece, keeps its previous visibility: a big area both
    # models half-kept is more likely a real (pale / blurred) shoe part.
    secc = sec[c]
    hide = (new < old - 32)
    keep_old = hide & (secc >= 128) & ~bg_removed
    hl2, hn2, hs2 = _components(hide & ~keep_old)
    shoe_px = max(1, int(confc.sum()))
    for i in range(hn2):
        region = hl2 == i + 1
        # a large piece is kept unless its colours clearly belong to the backdrop
        if hs2[i] > 0.01 * shoe_px and float(np.median(lr[region])) > -1.0:
            keep_old |= region
    # Never hide what the main model itself kept (alpha >= 128): hiding is only for
    # faint smears, and for backdrop-coloured blobs found above.
    keep_old |= (model_alpha[c] >= 128) & ~bg_removed
    new = np.where(keep_old, np.maximum(new, old), new)
    new = np.clip(new + 0.5, 0, 255).astype(np.uint8)
    zone = np.zeros_like(alpha, dtype=bool)
    zone[c] = True
    out = alpha.copy()
    out[c] = new
    shown = (out >= alpha_on) & (alpha < alpha_on)
    hidden = (out < alpha_on) & (alpha >= 16) & zone
    return zone, out, shown, hidden


_STATS = None  # set to a list to collect per-strip measurements (testing only)


def _dark_sole_trim(L: np.ndarray, alpha: np.ndarray, alpha_on: int, diag: float):
    """Find a thin dark strip the model cut off the lower edge of the shoe.

    Evidence needed for every pixel (nothing is guessed or painted):
      * it is dark (rubber black / dark design), and clearly darker than what
        lies a little further out from the shoe, so it has a real outer edge
        (a soft cast shadow or a dark table fades out and fails this test);
      * it lies within a thin band just outside the model's outline, in the
        lower half of the shoe (the sole zone);
      * it is joined to the shoe through other such pixels.
    Pixels of a strip whose band is mostly dark all the way out (a dark mass,
    not a thin edge) are left alone.

    Returns (mask of re-shown pixels, uint8 alpha for them). The alpha is
    graded from the photo's own lightness at the strip's outer edge, so the
    edge stays as soft as it is in the photo.
    """
    h, w = alpha.shape
    fg = alpha >= alpha_on
    empty = np.zeros_like(fg)
    if not fg.any():
        return empty, np.zeros_like(alpha)
    bb = _bbox(fg)
    w_max = max(4.0, 0.015 * diag)           # max strip thickness outside the outline
    dist, (iy, ix) = ndi.distance_transform_edt(~fg, return_indices=True)
    band = (dist > 0) & (dist <= w_max) & (alpha < alpha_on)
    # sole zone: lower half of the shoe, extended a little below it
    zone = np.zeros_like(fg)
    zone[bb[1] + int(0.5 * (bb[3] - bb[1])):min(h, bb[3] + int(w_max) + 2), :] = True
    band &= zone
    if not band.any():
        return empty, np.zeros_like(alpha)

    # outward direction = away from the nearest shoe pixel
    yy, xx = np.nonzero(band)
    vy, vx = yy - iy[yy, xx], xx - ix[yy, xx]
    nrm = np.hypot(vy, vx) + 1e-6
    vy, vx = vy / nrm, vx / nrm
    # lightest value a little further out (several steps, so a thick strip's
    # inner pixels still "see" past the strip's outer edge)
    steps = [max(2.0, w_max * f) for f in (0.25, 0.5, 0.75, 1.0, 1.25)]
    Ls = ndi.uniform_filter(L, 3)
    outer = np.full(len(yy), -1.0, dtype=np.float32)
    for g in steps:
        sy = np.clip(yy + vy * g, 0, h - 1)
        sx = np.clip(xx + vx * g, 0, w - 1)
        outer = np.maximum(outer, ndi.map_coordinates(Ls, [sy, sx], order=1))
    Lp = L[yy, xx]
    dark = (Lp < 35) & (outer - Lp >= 18)
    cand = np.zeros_like(fg)
    cand[yy[dark], xx[dark]] = True

    # must be joined to the shoe (touching its outline) through candidate pixels
    touching = _dilate_disk(fg, 1.5)
    cl, cn, csz = _components(cand)
    keep = np.zeros_like(fg)
    outer_full = np.zeros(L.shape, np.float32)
    outer_full[yy, xx] = outer
    for i in range(cn):
        region = cl == i + 1
        if csz[i] < 6 or not (region & touching).any():
            continue
        # a thin edge, not a dark mass: few pixels reach the outer band limit
        if float((dist[region] > 0.85 * w_max).mean()) > 0.25:
            continue
        if _STATS is not None:
            rL = L[region]
            _STATS.append(dict(px=int(csz[i]), bbox=_bbox(region), L_med=round(float(np.median(rL)), 1),
                               L_p90=round(float(np.percentile(rL, 90)), 1), L_std=round(float(rL.std()), 1),
                               out_med=round(float(np.median(outer_full[region])), 1),
                               d_p90=round(float(np.percentile(dist[region], 90)), 1),
                               touch=int((region & touching & ~fg).sum()),
                               a_med=int(np.median(alpha[region])), a_p75=int(np.percentile(alpha[region], 75)),
                               a_mean=round(float(alpha[region].mean()), 1)))
        keep |= region
    if not keep.any():
        return empty, np.zeros_like(alpha)

    # Graded alpha from the photo's own lightness: strip core -> 255,
    # backdrop just outside -> 0. Include a 2 px rim for the soft outer edge.
    rim = _dilate_disk(keep, 2) & band & ~keep
    Lcore = float(np.percentile(L[keep], 30))
    region = keep | rim
    ry, rx = np.nonzero(region)
    Lout = outer_full[ry, rx]
    # rim pixels may not have an outer sample if they failed the dark test;
    # use the strip's typical outer lightness there
    Lout = np.where(Lout > 0, Lout, float(np.median(outer_full[keep])))
    frac = np.clip((Lout - L[ry, rx]) / np.maximum(1.0, Lout - Lcore), 0, 1)
    out_alpha = np.zeros_like(alpha)
    out_alpha[ry, rx] = (frac * 255).astype(np.uint8)
    out_alpha[keep] = np.maximum(out_alpha[keep], 200)
    shown = out_alpha > alpha
    return keep | (rim & shown & (out_alpha >= alpha_on)), np.where(shown, out_alpha, 0).astype(np.uint8)


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------

def protect_and_inspect(src_rgb: np.ndarray, model_alpha: np.ndarray,
                        settings: Optional[GuardSettings] = None, second_alpha: Optional[np.ndarray] = None,
                        extra_alpha: Optional[np.ndarray] = None):
    """Return (protected_alpha uint8 HxW, DetailReport, debug dict of masks).

    src_rgb      : HxWx3 uint8, the original photo (never modified)
    model_alpha  : HxW uint8, alpha from the background-removal model
    second_alpha : optional HxW uint8 alpha from a second, detail-strong model
                   (ISNet). Used only as evidence for dark sole trim.
    """
    s = settings or GuardSettings()
    rep = DetailReport()
    src_rgb = np.asarray(src_rgb)
    alpha_in = np.asarray(model_alpha).astype(np.uint8)
    alpha = alpha_in.copy()
    h, w = alpha.shape
    debug = {}

    fg = alpha >= s.alpha_on
    if not fg.any():
        rep.add(NO_FOREGROUND, REVIEW, "The model found no shoe in this photo.")
        rep.status_hint = "FAILED"
        return alpha, rep, debug

    # --- main shoe = largest component plus any big companion parts ---------
    comp, n, sizes = _components(fg)
    largest = sizes.max()
    main_ids = [i + 1 for i, sz in enumerate(sizes) if sz >= 0.10 * largest]
    main = np.isin(comp, main_ids)
    shoe_area = int(main.sum())
    bb = _bbox(main)
    diag = float(np.hypot(bb[2] - bb[0], bb[3] - bb[1]))
    rep.metrics.update(image_size=f"{w}x{h}", shoe_area_px=shoe_area,
                       shoe_area_frac=round(shoe_area / (h * w), 4),
                       shoe_bbox=bb, model_components=int(n))

    if shoe_area < 0.01 * h * w:
        rep.add(FOREGROUND_TOO_SMALL, REVIEW,
                f"Detected shoe covers only {100 * shoe_area / (h * w):.1f}% of the photo; the model may have missed most of it.",
                shoe_area, bb)
    if shoe_area > 0.92 * h * w:
        rep.add(FOREGROUND_TOO_LARGE, REVIEW,
                "Almost the whole photo was kept; background removal probably failed.", shoe_area, bb)

    review_px = max(40, int(s.review_area_frac * shoe_area))

    def size(px):  # human-readable size relative to the shoe
        share = 100.0 * px / max(1, shoe_area)
        return f"an area of {share:.1f}% of the shoe" if share >= 0.1 else f"a small area ({px} px)"

    # --- background model ----------------------------------------------------
    lab = _srgb_to_lab(src_rgb)
    far_from_shoe = ~_dilate_disk(alpha >= 16, max(3, diag * 0.02))
    bg_est = _fit_background(lab, far_from_shoe)
    dlab = lab - bg_est
    dE = np.sqrt((dlab ** 2).sum(-1))
    if far_from_shoe.sum() > 50:
        noise = float(np.percentile(dE[far_from_shoe], 95))
    else:
        noise = 10.0
    T = max(s.min_contrast, 2.5 * noise)
    rep.metrics.update(bg_lab=[round(float(v), 1) for v in np.median(bg_est.reshape(-1, 3), 0)],
                       bg_noise_dE=round(noise, 2), contrast_threshold_dE=round(T, 2))
    busy = noise > 12
    if busy:
        rep.add(BUSY_BACKGROUND, REVIEW,
                f"Background is busy or patterned (variation dE {noise:.0f}), so the automatic edge checks cannot tell "
                "shoe from background here. Check the whole outline by eye (shoe tree, second shoe, props, reflections).")

    # shadow-like: darker than the backdrop with little hue/chroma change
    dL = dlab[..., 0]
    dchroma = np.sqrt(dlab[..., 1] ** 2 + dlab[..., 2] ** 2)
    shadow_like = (dL < -T * 0.5) & (dchroma < np.maximum(6.0, 0.35 * np.abs(dL))) & (dE < 40)
    # cast shadows sit at / under the lower part of the shoe; elsewhere a darker
    # neutral tone is more likely a grey/black shoe on a lighter backdrop
    shadow_zone = np.zeros_like(fg)
    shadow_zone[bb[1] + int(0.6 * (bb[3] - bb[1])):, :] = True
    shadow_like &= shadow_zone
    distinct = (dE > T) & ~shadow_like
    strong = (dE > 2 * T) & ~shadow_like
    bg_like = dE <= T

    # local texture: shoe material/stitching shows detail, plain backdrop does not
    Lc = lab[..., 0]
    mean = ndi.uniform_filter(Lc, 5)
    sq = ndi.uniform_filter(Lc * Lc, 5)
    local_std = np.sqrt(np.clip(sq - mean * mean, 0, None))
    bg_std = float(np.percentile(local_std[far_from_shoe], 95)) if far_from_shoe.sum() > 50 else 2.0
    textured = local_std > max(2.0, 2.0 * bg_std)

    restored = np.zeros_like(fg)

    # --- 1. holes inside the shoe -------------------------------------------
    filled = ndi.binary_fill_holes(main)
    holes = filled & ~main
    hl, hn, hsizes = _components(holes)
    genuine_gaps = 0
    hole_restored_px = 0
    for i in range(hn):
        region = hl == i + 1
        if np.median(dE[region]) > T and not shadow_like[region].mean() > 0.5:
            # enclosed by shoe and not background-coloured => model punched a hole in the shoe
            if s.restore_dropped:
                alpha[region] = 255
                restored |= region
            hole_restored_px += int(hsizes[i])
        else:
            genuine_gaps += 1  # e.g. gap between laces / heel loop showing backdrop
    rep.metrics.update(enclosed_gaps_kept=genuine_gaps, interior_hole_px=hole_restored_px)
    if hole_restored_px:
        sev = REVIEW if hole_restored_px >= review_px else INFO
        verb = "restored from the original photo" if s.restore_dropped else "NOT restored (restore is off)"
        rep.add(INTERIOR_HOLE_RESTORED, sev,
                f"Model removed {size(hole_restored_px)} inside the shoe that are not backdrop colour; {verb}.",
                hole_restored_px, _bbox(holes & distinct))

    # --- 2. semi-transparent areas inside the shoe ---------------------------
    silhouette = ndi.binary_fill_holes(alpha >= 64) & ndi.binary_dilation(filled, structure=_disk(2))
    interior = ndi.binary_erosion(silhouette, structure=_disk(2))
    partial = interior & (alpha < 250) & ~holes
    solidify = partial & (distinct | textured)
    if s.restore_dropped:
        alpha[solidify] = 255
        restored |= solidify
    ambiguous_partial = partial & ~solidify
    amb_px = int(ambiguous_partial.sum())
    rep.metrics.update(solidified_px=int(solidify.sum()), ambiguous_semi_transparent_px=amb_px)
    if amb_px >= review_px:
        rep.add(SEMI_TRANSPARENT_SHOE, REVIEW,
                f"Inside the shoe, {size(amb_px)} is partly transparent and matches the backdrop colour "
                "(often a white sole or pale edge); left as the model made it.",
                amb_px, _bbox(ambiguous_partial))

    # --- 3. shoe parts the model removed (attached to the shoe edge) ---------
    fg_now = alpha >= s.alpha_on
    band_r = max(3, int(diag * 0.03))
    band = _dilate_disk(fg_now, band_r) & ~fg_now
    cand = band & distinct & (alpha < s.alpha_on)
    cl, cn, csizes = _components(cand)
    # only parts attached to the MAIN shoe (not to detached debris)
    comp_m, n_m, sizes_m = _components(fg_now)
    main_m = np.isin(comp_m, [i + 1 for i, sz in enumerate(sizes_m) if sz >= 0.10 * sizes_m.max()])
    touching = ndi.binary_dilation(main_m, structure=np.ones((3, 3), bool))
    # ignore the model's normal soft anti-aliased edge: a real missing part
    # reaches well beyond the outline
    beyond_edge = ~ndi.binary_dilation(fg_now, structure=_disk(3))
    dropped_total = 0
    restored_total = 0
    dropped_mask = np.zeros_like(fg)
    for i in range(cn):
        if csizes[i] < 12:
            continue
        region = cl == i + 1
        if not (region & touching).any():
            continue
        if int((region & beyond_edge).sum()) < 12:
            continue
        dropped_total += int(csizes[i])
        dropped_mask |= region
        # strong evidence: clearly not backdrop AND textured (stitching/material),
        # and not sitting on the image border (props / table edges)
        strong_frac = float(strong[region].mean())
        tex_frac = float(textured[region].mean())
        on_border = region[0, :].any() or region[-1, :].any() or region[:, 0].any() or region[:, -1].any()
        # partial evidence from the model itself: it half-kept this area (e.g. faded white sole)
        model_partial = float(np.median(alpha[region])) >= 32
        clear = (strong_frac > 0.6 and tex_frac > 0.2) or (model_partial and float(distinct[region].mean()) > 0.8)
        # When a second model is available, it must agree this area is shoe.
        # Without this, dark bits of a busy backdrop (bubble wrap) next to the
        # sole were re-shown as small black dots.
        if clear and second_alpha is not None and second_alpha.shape == alpha.shape:
            clear = float((np.asarray(second_alpha)[region] >= s.alpha_on).mean()) >= 0.5
        if s.restore_dropped and clear and not on_border and csizes[i] <= 0.15 * shoe_area:
            alpha[region] = 255
            restored |= region
            restored_total += int(csizes[i])
    unresolved = dropped_total - restored_total
    rep.metrics.update(dropped_candidate_px=dropped_total, dropped_restored_px=restored_total)
    if unresolved >= review_px:
        rep.add(POSSIBLE_REMOVED_PART, REVIEW,
                f"Next to the shoe edge, {size(unresolved)} differs from the backdrop but was removed by the model "
                "(possible missing sole, lace, strap or edge).",
                unresolved, _bbox(dropped_mask & (alpha < s.alpha_on)))
    if restored_total:
        rep.add(RESTORED_DROPPED_PIXELS, REVIEW if restored_total >= review_px else INFO,
                f"Re-showed {size(restored_total)} of the original photo that the model had removed at the shoe edge; check it belongs to the shoe.",
                restored_total, _bbox(restored & dropped_mask))

    # --- 3b. dark sole trim next to a pale sole ------------------------------
    # White soles often have a black outsole edge, stripe or design along the
    # bottom. The model tends to cut that dark strip away. It is re-shown here
    # (alpha only, original pixels) when the evidence is clear.
    trim = None
    if second_alpha is not None and s.restore_dropped:
        trim, trim_alpha = _dark_trim_second_opinion(lab[..., 0], alpha, np.asarray(second_alpha, np.uint8),
                                                     s.alpha_on, diag)
    elif s.restore_dark_trim and s.restore_dropped:
        trim, trim_alpha = _dark_sole_trim(lab[..., 0], alpha, s.alpha_on, diag)
    if trim is not None:
        trim_px = int(trim.sum())
        if trim_px:
            alpha = np.maximum(alpha, trim_alpha)
            restored |= trim
            rep.add(DARK_TRIM_RESTORED, REVIEW if trim_px >= review_px else INFO,
                    f"Re-showed {size(trim_px)} of dark sole edge / outsole trim from the original photo "
                    "that the model had cut away.", trim_px, _bbox(trim))
        rep.metrics["dark_trim_restored_px"] = trim_px

    # --- 3c. sole rescue: white / pale sole and second-model union -----------
    if s.rescue_sole and s.restore_dropped:
        sole, sole_alpha = _sole_rescue(lab, shadow_like, alpha, alpha_in,
                                        None if second_alpha is None else np.asarray(second_alpha, np.uint8),
                                        s.alpha_on, diag)
        sole_px = int(sole.sum())
        if sole_px:
            alpha = np.maximum(alpha, sole_alpha)
            restored |= sole
            rep.add(SOLE_RESCUED, REVIEW if sole_px >= review_px else INFO,
                    f"Re-showed {size(sole_px)} of sole from the original photo that the model had cut away "
                    "(joined to the shoe and different from the backdrop).", sole_px, _bbox(sole))
        rep.metrics["sole_rescue_px"] = sole_px

    # --- 3d. sole edge refine: whole outsole as one clean shape --------------
    if s.refine_sole_edge and s.restore_dropped and second_alpha is not None:
        try:
            res = _sole_edge_refine(lab, alpha, alpha_in, np.asarray(second_alpha, np.uint8), shadow_like, s.alpha_on,
                                    None if extra_alpha is None else np.asarray(extra_alpha, np.uint8))
        except Exception as exc:  # keep the result of the steps above
            res = None
            rep.metrics["sole_refine_error"] = str(exc)
        if res is not None:
            zone, alpha_ref, shown, hidden = res
            restored = (restored & ~(zone & (alpha_ref < s.alpha_on))) | shown
            alpha = alpha_ref
            rep.metrics.update(sole_refine_shown_px=int(shown.sum()), sole_refine_hidden_px=int(hidden.sum()))
            if shown.any():
                rep.add(SOLE_EDGE_REFINED, INFO,
                        f"Sole edge re-traced from the photo: re-showed {size(int(shown.sum()))} of outsole "
                        f"and hid {size(int(hidden.sum()))} of blurry backdrop.", int(shown.sum()), _bbox(shown))

    # --- 4. detached pieces: fragments or specks -----------------------------
    fg_now = alpha >= s.alpha_on
    comp, n, sizes = _components(fg_now)
    main_now = np.isin(comp, [i + 1 for i, sz in enumerate(sizes) if sz >= 0.10 * sizes.max()]) if n else fg_now
    speck_px = 0
    frag_bg_px = 0
    frag_obj_px = 0
    frag_bg_mask = np.zeros_like(fg)
    frag_obj_mask = np.zeros_like(fg)
    if n:
        dist_to_main = ndi.distance_transform_edt(~main_now)
        for i in range(n):
            region = comp == i + 1
            if (region & main_now).any():
                continue
            sz = int(sizes[i])
            bgish = float(np.median(dE[region])) <= T or float(shadow_like[region].mean()) > 0.5
            far = float(dist_to_main[region].min()) > 0.02 * diag
            # Small loose specks NOT attached to the shoe are hidden. A small piece is
            # kept only when it is not backdrop-coloured AND the second model also
            # sees it as an object (could be a loose lace end). Shoe trees and other
            # attached parts are never touched here: they are part of the main shoe.
            second_ok = (second_alpha is not None and np.asarray(second_alpha).shape == alpha.shape
                         and float((np.asarray(second_alpha)[region] >= s.alpha_on).mean()) >= 0.5)
            tiny = sz < 0.0003 * shoe_area
            small = sz < 0.003 * shoe_area
            loose_speck = (bgish and far and sz < 0.001 * shoe_area) or tiny or (small and (bgish or not second_ok))
            if loose_speck and s.remove_bg_specks:
                alpha[region] = 0
                speck_px += sz
            elif bgish:
                frag_bg_px += sz
                frag_bg_mask |= region
            else:
                frag_obj_px += sz
                frag_obj_mask |= region
    # Faint see-through specks away from the shoe (alpha below the "shoe" level,
    # so they are not pieces above) would show as a haze and push the framing.
    if s.remove_bg_specks and n:
        far_zone = ~_dilate_disk(alpha >= s.alpha_on, max(3, 0.01 * diag))
        faint = far_zone & (alpha > 0) & (alpha < 64)
        if faint.any():
            speck_px += int(faint.sum())
            alpha[faint] = 0
    if speck_px:
        rep.add(SPECKS_REMOVED, INFO, f"Hid {size(speck_px)} of small loose specks not attached to the shoe.", speck_px)
    if frag_bg_px >= max(20, review_px // 4):
        rep.add(BACKGROUND_FRAGMENT, REVIEW,
                f"Backdrop-coloured fragments ({size(frag_bg_px)}) remain away from the shoe.",
                frag_bg_px, _bbox(frag_bg_mask))
    if frag_obj_px >= max(20, review_px // 4):
        rep.add(DETACHED_OBJECT, REVIEW,
                f"Separate pieces ({size(frag_obj_px)}) were kept that are not joined to the shoe "
                "(could be a lace end, tag, prop or debris).",
                frag_obj_px, _bbox(frag_obj_mask))

    # --- 5. background stuck to the shoe & cast shadow -----------------------
    fg_now = alpha >= s.alpha_on
    edge_zone = fg_now & ~_erode_disk(fg_now, max(2, int(diag * 0.01)))
    stuck = fg_now & bg_like & ~textured & ~restored
    sl, sn, ssizes = _components(stuck)
    attached_px = 0
    attached_mask = np.zeros_like(fg)
    for i in range(sn):
        if ssizes[i] < review_px:
            continue
        region = sl == i + 1
        if (region & edge_zone).any():
            attached_px += int(ssizes[i])
            attached_mask |= region
    if attached_px:
        rep.add(ATTACHED_BACKGROUND, REVIEW,
                f"At the shoe edge, {size(attached_px)} looks like plain backdrop "
                "(leftover background, or a white/pale shoe part with almost no contrast).",
                attached_px, _bbox(attached_mask))

    shadow_kept = fg_now & shadow_like & ~textured & ~_erode_disk(fg_now, max(4, int(diag * 0.04)))
    shl, shn, shsizes = _components(shadow_kept)
    shadow_px = 0
    shadow_mask = np.zeros_like(fg)
    for i in range(shn):
        if shsizes[i] < review_px:
            continue
        region = shl == i + 1
        if (region & edge_zone).any():
            shadow_px += int(shsizes[i])
            shadow_mask |= region
    if shadow_px:
        rep.add(SHADOW_INCLUDED, REVIEW,
                f"At the shoe edge, {size(shadow_px)} looks like cast shadow rather than shoe.",
                shadow_px, _bbox(shadow_mask))

    # --- 6. outline contrast, white sole check -------------------------------
    outline = fg_now & ~ndi.binary_erosion(fg_now, structure=np.ones((3, 3), bool))
    inner = ndi.binary_erosion(fg_now, structure=_disk(3)) & ~ndi.binary_erosion(fg_now, structure=_disk(6))
    # contrast of the shoe just inside the outline vs the backdrop model
    inner_dE = np.where(inner, dE, np.nan)
    near_inner = ndi.maximum_filter(np.nan_to_num(inner_dE, nan=-1), size=9)
    low = outline & (near_inner >= 0) & (near_inner < T)
    outline_px = int(outline.sum())
    low_frac = float(low.sum()) / max(1, outline_px)
    rep.metrics.update(low_contrast_outline_frac=round(low_frac, 3))
    if low_frac >= s.low_contrast_outline_frac:
        rep.add(LOW_CONTRAST_OUTLINE, REVIEW,
                f"{100 * low_frac:.0f}% of the shoe outline barely differs from the backdrop; edges there are uncertain.",
                int(low.sum()), _bbox(low))

    bb2 = _bbox(fg_now) or bb
    sole_band = np.zeros_like(fg)
    y_sole = bb2[1] + int(0.75 * (bb2[3] - bb2[1]))
    sole_band[y_sole:bb2[3], bb2[0]:bb2[2]] = True
    sole_px = fg_now & sole_band
    Lv, chroma = lab[..., 0], np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    white = (Lv > 80) & (chroma < 12)
    white_sole_frac = float((sole_px & white).sum()) / max(1, int(sole_px.sum()))
    bg_L = float(np.median(bg_est[..., 0]))
    sole_outline = outline & sole_band
    sole_low = float((low & sole_band).sum()) / max(1, int(sole_outline.sum()))
    rep.metrics.update(white_sole_frac=round(white_sole_frac, 3), backdrop_L=round(bg_L, 1),
                       sole_low_contrast_frac=round(sole_low, 3))
    if white_sole_frac > 0.25 and bg_L > 75 and sole_low > 0.15:
        rep.add(WHITE_SOLE_LOW_CONTRAST, REVIEW,
                f"White/pale sole on a light backdrop: {100 * sole_low:.0f}% of the sole outline has almost no contrast, "
                "so sole edges cannot be confirmed automatically.",
                int((low & sole_band).sum()), _bbox(low & sole_band))

    # --- 7. frame edges --------------------------------------------------------
    edges = {"top": fg_now[0, :].sum(), "bottom": fg_now[-1, :].sum(),
             "left": fg_now[:, 0].sum(), "right": fg_now[:, -1].sum()}
    touched = [k for k, v in edges.items() if v > 3]
    if touched:
        rep.add(TOUCHES_FRAME, REVIEW,
                f"Shoe touches the photo edge ({', '.join(touched)}); part of the shoe may be outside the frame.")

    # On a busy backdrop the colour-contrast checks below compare the shoe with a
    # background model that does not fit, and flag most of the shoe (seen on real
    # room photos: "plain backdrop" over a black shoe). Their messages are dropped
    # and replaced by BUSY_BACKGROUND, which already forces REVIEW. Mask decisions
    # are not affected: this only changes which messages are shown.
    if busy:
        noisy = (ATTACHED_BACKGROUND, LOW_CONTRAST_OUTLINE, SHADOW_INCLUDED, WHITE_SOLE_LOW_CONTRAST)
        rep.flags = [f for f in rep.flags if f.code not in noisy]
        attached_mask = np.zeros_like(fg); shadow_mask = np.zeros_like(fg); low = np.zeros_like(fg)

    rep.metrics["restored_total_px"] = int(restored.sum())
    rep.metrics["alpha_changed_px"] = int((alpha != alpha_in).sum())

    if any(f.code in (NO_FOREGROUND,) for f in rep.flags):
        rep.status_hint = "FAILED"
    elif rep.review_flags:
        rep.status_hint = "REVIEW"
    else:
        rep.status_hint = "PASS"

    debug.update(restored=restored, dropped=dropped_mask & (alpha < s.alpha_on),
                 ambiguous=ambiguous_partial, frag=frag_bg_mask | frag_obj_mask,
                 attached=attached_mask, shadow=shadow_mask, low_outline=low)
    return alpha, rep, debug


def overlay_image(src_rgb: np.ndarray, alpha: np.ndarray, debug: dict) -> Image.Image:
    """Review overlay on the ORIGINAL photo (for display only, never exported).

    grey   = what was removed as background
    cyan   = original pixels made visible again by detail protection
    red    = possible removed shoe parts (still hidden)
    magenta= semi-transparent, backdrop-coloured areas inside the shoe
    orange = detached fragments / objects kept
    yellow = backdrop-like or shadow areas kept at the edge, low-contrast outline
    """
    base = np.asarray(src_rgb).astype(np.float32).copy()
    removed = alpha < 128
    base[removed] = base[removed] * 0.35 + np.array([128, 128, 128]) * 0.65
    colours = [("low_outline", (255, 220, 0)), ("attached", (255, 220, 0)), ("shadow", (255, 220, 0)),
               ("frag", (255, 140, 0)), ("ambiguous", (230, 0, 230)), ("dropped", (255, 0, 0)),
               ("restored", (0, 220, 255))]
    for key, col in colours:
        m = debug.get(key)
        if m is None or not m.any():
            continue
        if key == "low_outline":
            m = ndi.binary_dilation(m, structure=_disk(2))
        base[m] = base[m] * 0.3 + np.array(col) * 0.7
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")


def analyze(src_rgb: np.ndarray, alpha: np.ndarray, settings: Optional[GuardSettings] = None) -> DetailReport:
    """Detection only: report on an existing alpha without returning a changed mask.

    Used by the QC step. Pass the alpha that will actually be exported.
    """
    s = settings or GuardSettings()
    s = GuardSettings(**{**asdict(s), "restore_dropped": False, "remove_bg_specks": False,
                                         "restore_dark_trim": False, "rescue_sole": False,
                                         "refine_sole_edge": False})
    _, report, _ = protect_and_inspect(src_rgb, alpha, s)
    return report
