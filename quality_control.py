"""Automatic quality control for Shoe Photo Studio: PASS / REVIEW / FAILED.

Read-only: these checks look at the original photo and the background-removal
mask and never change a pixel. Any doubt, or any check that cannot run, gives
REVIEW. PASS only means "no obvious issue found"; a person must still look.

Used by app.py: run_quality_control(src_rgb, alpha, analysis=None).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

QC_PASS, QC_REVIEW, QC_FAILED = "PASS", "REVIEW", "FAILED"
QC_RANK = {QC_PASS: 0, QC_REVIEW: 1, QC_FAILED: 2}
QC_ICON = {QC_PASS: "🟢", QC_REVIEW: "🟠", QC_FAILED: "🔴"}
QC_MEANING = {
    QC_PASS: "No obvious issue detected. Visual inspection is still required.",
    QC_REVIEW: "Possible missing shoe detail or background-removal problem. Check carefully before use.",
    QC_FAILED: "Processing error or unusable result. Not included in the ZIP.",
}
QC_WORK_SIDE = 800  # analysis resolution (longest side, pixels)


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB (..., 3) -> CIE Lab (D65), float32."""
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]], dtype=np.float32)
    xyz = c @ m.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _worst(a: str, b: str) -> str:
    return a if QC_RANK[a] >= QC_RANK[b] else b


def _external_detail_report(src_np: np.ndarray, alpha: np.ndarray):
    """Optional: merge flags from shoe_detail_guard.py if it sits next to app.py."""
    try:
        import shoe_detail_guard as guard  # noqa: F401
    except ImportError:
        return None
    fn = getattr(guard, "analyze", None) or getattr(guard, "analyse", None)
    if fn is None:
        return {"status": QC_REVIEW, "reasons": ["Detail-protection module found but has no analyze() function; result not verified by it."]}
    report = fn(src_np, alpha)
    get = (lambda k, d=None: report.get(k, d)) if isinstance(report, dict) else (lambda k, d=None: getattr(report, k, d))
    hint = str(get("status_hint", QC_PASS) or QC_PASS).upper()
    status = hint if hint in QC_RANK else QC_REVIEW
    reasons = []
    for flag in get("flags", []) or []:
        fget = (lambda k, d=None: flag.get(k, d)) if isinstance(flag, dict) else (lambda k, d=None: getattr(flag, k, d))
        sev = str(fget("severity", "review")).lower()
        if sev in ("review", "failed", "error"):
            reasons.append(str(fget("message") or fget("code") or "Detail-protection flag"))
            status = _worst(status, QC_FAILED if sev in ("failed", "error") else QC_REVIEW)
    return {"status": status, "reasons": reasons}


def assess_quality(src_np: np.ndarray, alpha: np.ndarray) -> dict:
    """Grade one cut-out. Returns {"status", "reasons", "metrics"}.

    src_np: original photo, uint8 H x W x 3.  alpha: model mask, uint8 H x W.
    """
    from scipy import ndimage as ndi

    reasons: list[str] = []
    metrics: dict = {}
    status = QC_PASS

    def flag(new_status: str, text: str):
        nonlocal status
        status = _worst(status, new_status)
        reasons.append(text)

    full_h, full_w = alpha.shape
    # Work on a reduced copy for speed; the result image is not touched.
    scale = min(1.0, QC_WORK_SIDE / max(full_h, full_w))
    if scale < 1.0:
        size = (max(1, round(full_w * scale)), max(1, round(full_h * scale)))
        rgb = np.array(Image.fromarray(src_np).resize(size, Image.Resampling.BOX))
        a = np.array(Image.fromarray(alpha).resize(size, Image.Resampling.BILINEAR))
    else:
        rgb, a = src_np, alpha
    h, w = a.shape
    fg = a >= 128
    fg_px = int(fg.sum())
    total = h * w

    # --- 1. Is there a usable foreground at all? ---------------------------
    if fg_px == 0:
        if (a > 25).sum() > 0.005 * h * w:
            flag(QC_FAILED, "The model could not confidently separate the shoe: the mask is only semi-transparent.")
        else:
            flag(QC_FAILED, "No shoe was detected in this photo.")
        return {"status": status, "reasons": reasons, "metrics": metrics}
    area = fg_px / total
    metrics["shoe_area_pct"] = round(100 * area, 2)
    if area < 0.005:
        flag(QC_FAILED, "Detected object is far too small to be the shoe (under 0.5% of the photo).")
        return {"status": status, "reasons": reasons, "metrics": metrics}
    if area > 0.97:
        flag(QC_FAILED, "Background was not separated: almost the whole photo was kept.")
        return {"status": status, "reasons": reasons, "metrics": metrics}

    ys, xs = np.where(fg)
    shoe_px_long = (max(xs.max() - xs.min(), ys.max() - ys.min()) + 1) / scale
    metrics["shoe_long_side_px"] = int(shoe_px_long)
    if shoe_px_long < 150:
        flag(QC_FAILED, f"Shoe is only about {int(shoe_px_long)} px long in the original photo: too small to use.")
        return {"status": status, "reasons": reasons, "metrics": metrics}
    if shoe_px_long < 600:
        flag(QC_REVIEW, f"Low resolution: the shoe is about {int(shoe_px_long)} px long in the original, so it may look soft.")
    if area < 0.03:
        flag(QC_REVIEW, "Shoe fills a very small part of the photo; the model may have picked the wrong object.")
    if area > 0.85:
        flag(QC_REVIEW, "Kept area fills most of the photo; background may not have been fully removed.")

    # --- 2. Shoe cut off by the photo edge ----------------------------------
    band = max(2, round(0.004 * max(h, w)))
    sides = {"top": fg[:band, :], "bottom": fg[-band:, :], "left": fg[:, :band], "right": fg[:, -band:]}
    touching = [name for name, strip in sides.items() if strip.sum() > max(3, 0.002 * fg_px / band)]
    metrics["touches_edges"] = ",".join(touching)
    if touching:
        flag(QC_REVIEW, f"Shoe touches the {' and '.join(touching)} edge of the photo; part of it may be outside the frame.")

    # --- 3. Separate pieces (background fragments or detached parts) --------
    labels, n = ndi.label(fg, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())[1:] if n else np.array([], dtype=int)
    main_label = int(np.argmax(sizes)) + 1
    main_size = int(sizes.max())
    min_piece = max(25, int(0.002 * main_size))
    extra = sorted([int(s) for i, s in enumerate(sizes, start=1) if i != main_label and s >= min_piece], reverse=True)
    metrics["extra_pieces"] = len(extra)
    if extra:
        if extra[0] >= 0.25 * main_size:
            flag(QC_REVIEW, "Two large separate objects were kept (possibly a pair, a second item, or a shoe split in two).")
        else:
            flag(QC_REVIEW, f"{len(extra)} small separate piece(s) kept away from the shoe: possible background fragments or a detached shoe part.")
    main = labels == main_label

    # --- 4. Background colour model from the photo border -------------------
    lab = _srgb_to_lab(rgb)
    bw = max(3, round(0.03 * max(h, w)))
    border = np.zeros((h, w), dtype=bool)
    border[:bw, :] = border[-bw:, :] = True
    border[:, :bw] = border[:, -bw:] = True
    bg_sample = border & (a < 64)
    if bg_sample.sum() < 0.25 * border.sum():
        flag(QC_REVIEW, "Too little clean background around the shoe to judge the cut-out reliably.")
    if bg_sample.sum() < 50:
        metrics["bg_estimate"] = "unavailable"
        return {"status": status, "reasons": reasons, "metrics": metrics}
    bg_lab = np.median(lab[bg_sample], axis=0)
    dist = np.linalg.norm(lab - bg_lab, axis=-1)
    bg_spread = float(np.percentile(dist[bg_sample], 90))
    thresh = max(12.0, 1.5 * bg_spread + 6.0)
    metrics["bg_variation"] = round(bg_spread, 1)
    busy_bg = bg_spread > 25
    if busy_bg:
        flag(QC_REVIEW, "Background is busy or uneven, so the shoe cannot be checked against it automatically; check the whole outline by eye.")
    non_bg = dist > thresh

    # Shadows: darker than the backdrop with little colour change. Soft shadows
    # are not shoe; very dark ones may be a black sole, so they still count.
    dL = lab[..., 0] - bg_lab[0]
    dC = np.hypot(lab[..., 1] - bg_lab[1], lab[..., 2] - bg_lab[2])
    shadow_like = (dL < 0) & (dC < 8) & (-dL < 35)
    removed_suspect = (a < 128) & non_bg & ~shadow_like

    # --- 5. Shoe colour blends into background ------------------------------
    inner = ndi.binary_erosion(main, iterations=2)
    blend = 0.0
    if inner.sum() > 0:
        blend = float((~non_bg[inner]).mean())
        metrics["shoe_like_background_pct"] = round(100 * blend, 1)
        # Skipped on a busy background: the tolerance grows with the background's
        # variation, so most of any shoe then "matches" it (seen: 100% on a black shoe).
        if blend > 0.25 and not busy_bg:
            flag(QC_REVIEW, f"About {round(100 * blend)}% of the shoe is the same colour as the background (e.g. white sole on white); edges may be wrong.")

    # --- 6. Possible removed shoe parts next to the shoe --------------------
    reach = max(3, round(0.03 * max(h, w)))
    filled = ndi.binary_fill_holes(fg)
    near = ndi.binary_dilation(filled, iterations=reach) & ~filled
    cand = removed_suspect & near
    cl, cn = ndi.label(cand, structure=np.ones((3, 3), dtype=bool))
    removed_px = 0
    if cn:
        csz = np.bincount(cl.ravel())[1:]
        removed_px = int(csz[csz >= 12].sum())
    metrics["possibly_removed_pct"] = round(100 * removed_px / fg_px, 2)
    if removed_px > max(30, 0.004 * fg_px):
        flag(QC_REVIEW, f"Possible shoe parts removed: non-background-coloured areas next to the shoe were cut away ({metrics['possibly_removed_pct']}% of shoe size). Check soles, laces, straps and heels.")

    # --- 7. Gaps inside the shoe that do not show background ----------------
    holes = ndi.binary_fill_holes(main) & ~main
    hl, hn = ndi.label(holes)
    bad_holes = 0
    for i in range(1, hn + 1):
        region = hl == i
        if region.sum() < max(12, 0.002 * main_size):
            continue
        # A real gap (between laces, under an arch) shows the backdrop colour.
        if float(np.median(dist[region])) > thresh:
            bad_holes += 1
    metrics["suspicious_gaps"] = bad_holes
    if bad_holes:
        flag(QC_REVIEW, f"{bad_holes} gap(s) inside the shoe were made transparent but do not look like background: possible removed lace, eyelet or lining.")

    # --- 8. Background-coloured areas kept on the shoe's outline ------------
    bg_kept = main & ~non_bg
    rim = main & ~ndi.binary_erosion(main, iterations=3)
    thick = ndi.binary_opening(bg_kept, iterations=2)
    tl, tn = ndi.label(thick)
    frag_px = 0
    if tn:
        touch_ids = np.unique(tl[rim & thick])
        touch_ids = touch_ids[touch_ids > 0]
        if touch_ids.size:
            tsz = np.bincount(tl.ravel())
            frag_px = int(tsz[touch_ids].sum())
    metrics["background_kept_pct"] = round(100 * frag_px / fg_px, 2)
    # Skipped when check 5 already flagged the shoe/background colour overlap.
    if blend <= 0.25 and not busy_bg and frag_px > max(40, 0.01 * fg_px):
        flag(QC_REVIEW, f"Background-coloured area kept on the shoe outline ({metrics['background_kept_pct']}% of shoe size): possible background fragment, or a shoe part the same colour as the backdrop.")

    # --- 9. Model uncertainty (semi-transparent shoe areas) -----------------
    semi = (a > 25) & (a < 230)
    soft_core = semi & ndi.binary_erosion(ndi.binary_dilation(fg, iterations=1), iterations=4)
    semi_pct = float(soft_core.sum()) / fg_px
    metrics["uncertain_mask_pct"] = round(100 * semi_pct, 2)
    if semi_pct > 0.02:
        flag(QC_REVIEW, f"The model was unsure about parts of the shoe ({metrics['uncertain_mask_pct']}% left semi-transparent).")

    return {"status": status, "reasons": reasons, "metrics": metrics}


def run_quality_control(src_np: np.ndarray, alpha: np.ndarray, analysis: dict | None = None) -> dict:
    """assess_quality plus optional detail-guard flags and Smart Contrast
    analysis (background_intel.py). Never raises."""
    try:
        result = assess_quality(src_np, alpha)
    except Exception as exc:  # a check that cannot run is never a PASS
        result = {"status": QC_REVIEW, "reasons": [f"Automatic quality check could not complete ({exc})."], "metrics": {}}
    try:
        ext = _external_detail_report(src_np, alpha)
    except Exception as exc:
        ext = {"status": QC_REVIEW, "reasons": [f"Detail-protection check could not complete ({exc})."]}
    if ext:
        result["status"] = _worst(result["status"], ext["status"])
        for r in ext["reasons"]:
            if r not in result["reasons"]:
                result["reasons"].append(r)
    try:
        if analysis and analysis.get("blends_with_original_bg"):
            edge = analysis.get("original_bg_blend_share")
            colour = analysis.get("original_bg_similar_colour_share")
            parts = []
            if edge is not None:
                parts.append(f"{round(100 * float(edge))}% of the outline")
            if colour is not None:
                parts.append(f"{round(100 * float(colour))}% of the shoe's main colours")
            text = ("Shoe blends into the original background" + (f" ({', '.join(parts)})" if parts else "")
                    + "; background removal is unreliable here, check the whole shoe and its outline carefully.")
            result["status"] = _worst(result["status"], QC_REVIEW)
            result["reasons"].append(text)
    except Exception:
        result["status"] = _worst(result["status"], QC_REVIEW)
        result["reasons"].append("Smart Contrast analysis could not be read.")
    if result["status"] != QC_PASS and not result["reasons"]:
        result["reasons"].append("Flagged by an automatic check without further detail.")
    return result
