from __future__ import annotations

import gc
import io
import hashlib
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# Streamlit Cloud reruns app.py after an update but can keep the OLD copies of
# our own modules in memory. Reload any of them whose file changed on disk.
import importlib as _importlib
import sys as _sys
for _name in ("shoe_detail_guard", "background_intel", "studio_layout", "quality_control"):
    _mod = _sys.modules.get(_name)
    if _mod is not None and getattr(_mod, "__file__", None):
        _mtime = Path(_mod.__file__).stat().st_mtime
        if getattr(_mod, "_studio_mtime", None) != _mtime:
            _importlib.reload(_mod)
            _mod._studio_mtime = _mtime

import background_intel as bgi
import shoe_detail_guard as sdg
import studio_layout
from quality_control import (
    QC_FAILED, QC_ICON, QC_MEANING, QC_PASS, QC_RANK, QC_REVIEW, run_quality_control,
)

APP_TITLE = "Shoe Photo Studio"
SUPPORTED = ("jpg", "jpeg", "png", "webp")

st.set_page_config(page_title=APP_TITLE, page_icon="👟", layout="wide")

# ---- Password gate (so only people with the password can use the online link) ----
# The password lives in studio_password.txt next to this file. Change it there.
def _password_gate():
    import hmac
    pw_file = Path(__file__).with_name("studio_password.txt")
    try:
        expected = pw_file.read_text(encoding="utf-8").strip()
    except OSError:
        expected = ""
    if not expected:
        # Online copy: the password can be set as a Streamlit secret named studio_password.
        try:
            expected = str(st.secrets.get("studio_password", "")).strip()
        except Exception:
            expected = ""
    if not expected:
        return  # no password configured for this copy: open to anyone with the link
    if st.session_state.get("_studio_ok"):
        return
    st.title("👟 Shoe Photo Studio")
    with st.form("login"):
        typed = st.text_input("Password", type="password")
        go = st.form_submit_button("Enter")
    if go:
        if hmac.compare_digest(typed.strip().encode(), expected.encode()):
            st.session_state["_studio_ok"] = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()

_password_gate()

st.markdown("""
<style>
    .block-container {max-width: 1300px; padding-top: 1.4rem; padding-bottom: 3rem;}
    .stCaption {color: #687386;}
    div[data-testid="stMetric"] {background: #f7f8fa; border: 1px solid #e7eaf0; padding: 12px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

st.title("👟 Shoe Photo Studio")
st.caption("Batch-process multiple shoes while keeping each shoe's photographs and product details together.")

def _lean_onnx_options():
    # Lean ONNX settings: same models and identical results, much less memory (free hosting).
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return opts

MAIN_MODEL = "u2net"

@st.cache_resource(show_spinner="Loading the background-removal model…")
def get_removal_session():
    # Online copy: U2-Net as main model to fit the free hosting memory. The laptop
    # uses BiRefNet (set MAIN_MODEL = "birefnet-general-lite" here if the host has the memory).
    from rembg import new_session
    try:
        return new_session(MAIN_MODEL, sess_opts=_lean_onnx_options())
    except Exception:
        return new_session("u2net", sess_opts=_lean_onnx_options())

@st.cache_resource(show_spinner="Loading the third check model…")
def get_extra_session():
    from rembg import new_session
    return new_session("u2net", sess_opts=_lean_onnx_options())

def extra_opinion_alpha(src_np):
    if MAIN_MODEL == "u2net":
        return None
    from rembg import remove
    try:
        res = remove(Image.fromarray(src_np, mode="RGB"), session=get_extra_session())
        if isinstance(res, bytes):
            res = Image.open(io.BytesIO(res))
        return np.array(res.convert("RGBA").getchannel("A"), dtype=np.uint8)
    except Exception:
        return None

@st.cache_resource(show_spinner="Loading the detail-check model…")
def get_detail_session():
    # Second model (ISNet). Only used as evidence for keeping dark sole edges
    # (black outsole strip on a white sole) that the main model cuts away.
    from rembg import new_session
    return new_session("isnet-general-use", sess_opts=_lean_onnx_options())

def second_opinion_alpha(src_np):
    from rembg import remove
    try:
        res = remove(Image.fromarray(src_np, mode="RGB"), session=get_detail_session())
        if isinstance(res, bytes):
            res = Image.open(io.BytesIO(res))
        return np.array(res.convert("RGBA").getchannel("A"), dtype=np.uint8)
    except Exception:
        return None  # detail protection still runs, just without the dark-sole check

def image_from_upload(raw: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGBA" if "transparency" in img.info else "RGB")
    return img

def capture_datetime(raw: bytes):
    """Read camera capture time when present. Returns datetime or None."""
    try:
        with Image.open(io.BytesIO(raw)) as im:
            exif = im.getexif()
            value = exif.get(36867) or exif.get(306)  # DateTimeOriginal / DateTime
            if not value:
                return None
            value = str(value).strip()
            for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                try:
                    return datetime.strptime(value, fmt)
                except ValueError:
                    pass
    except Exception:
        pass
    return None

# Large photos: the shoe is FOUND on a working copy no longer than this (pixels),
# then CUT from the full-size original. Exported shoe pixels always come from the
# original photo at full resolution; only the mask is scaled up.
WORK_MAX_SIDE = 2000  # online version: kept at 2000 to fit the free hosting memory (laptop uses 3000)
# If the original is more than this many times larger than the working copy, the
# scaled-up edge may be a couple of pixels off, so the photo always goes to REVIEW.
UPSCALE_REVIEW_FACTOR = 2.0


def make_cutout(raw: bytes, padding_percent: int, output_size: int, protect_details: bool = True):
    from rembg import remove
    source = image_from_upload(raw).convert("RGB")
    full_np = np.array(source)
    full_w, full_h = source.size
    work_scale = min(1.0, WORK_MAX_SIDE / max(full_w, full_h))
    if work_scale < 1.0:
        work_size = (max(1, round(full_w * work_scale)), max(1, round(full_h * work_scale)))
        src_np = np.array(source.resize(work_size, Image.Resampling.LANCZOS))
    else:
        src_np = full_np
    session = get_removal_session()
    model_result = remove(Image.fromarray(src_np, mode="RGB"), session=session)
    if isinstance(model_result, bytes):
        model_result = Image.open(io.BytesIO(model_result)).convert("RGBA")
    else:
        model_result = model_result.convert("RGBA")
    alpha = np.array(model_result.getchannel("A"), dtype=np.uint8)

    # Shoe-detail protection: only changes the visibility (alpha) of ORIGINAL photo
    # pixels, using evidence from the photo. Shoe RGB pixels are never painted or invented.
    detail_report, detail_overlay = None, None
    if protect_details:
        try:
            protected, detail_report, dbg = sdg.protect_and_inspect(src_np, alpha,
                                                                    second_alpha=second_opinion_alpha(src_np),
                                                                    extra_alpha=extra_opinion_alpha(src_np))
            detail_overlay = sdg.overlay_image(src_np, protected, dbg)
            detail_overlay.thumbnail((1000, 1000))
            alpha = protected
        except Exception as exc:  # fall back to the plain model mask, and say so
            detail_report = {"error": str(exc)}

    # Mask found on the working copy; scale it up to the original (mask only).
    work_alpha = alpha
    if src_np is not full_np:
        alpha = np.array(Image.fromarray(work_alpha).resize((full_w, full_h), Image.Resampling.BILINEAR), dtype=np.uint8)

    # Same clear margin on every side, centred; a shoe cut off at the photo edge sits flush with that canvas edge.
    canvas, (left, top, right, bottom) = studio_layout.frame_cutout(full_np, alpha, output_size, padding_percent)
    # Background intelligence: measures colours only, never changes pixels.
    try:
        analysis = bgi.analyse_shoe(src_np, work_alpha)
    except Exception as exc:
        analysis = {"error": str(exc)}
    # The mask travels with the analysis so quality control can inspect it (at
    # working-copy size, with the matching working copy of the photo); the
    # processing loop removes both again before storing results.
    analysis = dict(analysis)
    analysis["alpha"] = work_alpha
    analysis["qc_src"] = src_np
    analysis["work_factor"] = 1.0 / work_scale
    analysis["work_size"] = (src_np.shape[1], src_np.shape[0])
    analysis["detail_report"] = detail_report
    analysis["detail_overlay"] = detail_overlay
    return source, canvas, (left, top, right, bottom), analysis

def png_bytes(img: Image.Image) -> bytes:
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()

def jpeg_bytes(img: Image.Image, bg_rgb=(255, 255, 255), shadow: bool = False) -> bytes:
    flat = studio_layout.compose(img, bg_rgb, shadow)
    out = io.BytesIO()
    flat.save(out, format="JPEG", quality=95, subsampling=0, optimize=True)
    return out.getvalue()

OUTPUT_FORMATS = [
    "Transparent PNG",
    "White background JPEG",
    "Light grey background JPEG",
    "Smart Contrast background JPEG",
]

def smart_background_for(analyses):
    """One Smart Contrast choice per shoe group, so a product's photos match."""
    usable = [a for a in analyses if a and "edge_lab" in a]
    if not usable:
        return {
            "name": "White", "rgb": bgi.WHITE, "blend_share": None, "low_contrast": True,
            "reason": "Colour analysis was not available for this shoe, so white was used. Check it closely.",
            "scores": {},
        }
    return bgi.choose_smart_background(usable)

def output_background(output_format: str, smart_choice):
    """Return (background name, RGB or None for transparent)."""
    if output_format == "White background JPEG":
        return "White", bgi.WHITE
    if output_format == "Light grey background JPEG":
        return "Light Grey", bgi.LIGHT_GREY
    if output_format == "Smart Contrast background JPEG":
        return smart_choice["name"], smart_choice["rgb"]
    return "Transparent", None

def render_output(img: Image.Image, bg_rgb, shadow: bool = False):
    """Return (bytes, extension, mime) for the selected background."""
    if bg_rgb is None:
        return png_bytes(img), "png", "image/png"  # transparent PNG: no shadow added
    return jpeg_bytes(img, bg_rgb, shadow), "jpg", "image/jpeg"

def contrast_warning(bg_name: str, smart_choice) -> str | None:
    """Warn when the chosen background would hide part of the shoe's edge."""
    if bg_name == "Transparent" or bg_name == smart_choice.get("name"):
        return None  # this IS the background Smart Contrast picked for the shoe
    share = smart_choice.get("scores", {}).get(bg_name, smart_choice.get("blend_share"))
    if share is None:
        return "Colour analysis unavailable: check edge contrast manually."
    if share > bgi.MAX_BLEND_SHARE:
        return (f"About {share:.0%} of this shoe's edge has low contrast on {bg_name.lower()}. "
                f"Smart Contrast would use {smart_choice['name'].lower()}.")
    return None

def safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem).strip("_")
    return cleaned or "shoe"

def record_key(index: int, filename: str, raw: bytes) -> str:
    digest = hashlib.sha1(raw).hexdigest()[:10]
    return f"{index}-{safe_stem(filename)}-{digest}"

def suggest_groups(records, gap_minutes: int):
    """Use chronological EXIF times only when every image has a usable timestamp."""
    if records and all(r["captured"] is not None for r in records):
        ordered = sorted(records, key=lambda r: (r["captured"], r["original_index"]))
        groups = []
        group_no = 1
        previous = None
        for rec in ordered:
            if previous is not None:
                gap = (rec["captured"] - previous).total_seconds() / 60
                if gap > gap_minutes:
                    group_no += 1
            groups.append((rec, group_no))
            previous = rec["captured"]
        return groups, True
    ordered = sorted(records, key=lambda r: r["original_index"])
    return [(rec, 1) for rec in ordered], False

if "processed" not in st.session_state:
    st.session_state.processed = {}
if "metadata_by_group" not in st.session_state:
    st.session_state.metadata_by_group = {}
if "group_assignments" not in st.session_state:
    st.session_state.group_assignments = {}
if "export_zip" not in st.session_state:
    st.session_state.export_zip = None
if "export_csv" not in st.session_state:
    st.session_state.export_csv = None

with st.container(border=True):
    st.subheader("1. Upload all shoe photographs")
    uploads = st.file_uploader(
        "Select multiple photographs from your PC or USB",
        type=list(SUPPORTED),
        accept_multiple_files=True,
        help="Select the photographs together. Original files are not modified."
    )

if not uploads:
    st.info("Select the photographs for your shoe collection to begin.")
    st.markdown("**Workflow:** Upload all photos → check suggested groups → enter details once per shoe → Process All → export.")
    st.stop()

records = []
for idx, uploaded in enumerate(uploads):
    raw = uploaded.getvalue()
    key = record_key(idx, uploaded.name, raw)
    records.append({
        "key": key,
        "filename": uploaded.name,
        "raw": raw,
        "captured": capture_datetime(raw),
        "original_index": idx,
    })

# Prefer chronological order only when all images carry EXIF capture times.
gap_default = 3
with st.sidebar:
    st.header("Batch settings")
    output_size = st.selectbox("Square output canvas", [2000, 3000], index=0, format_func=lambda x: f"{x} × {x} px")
    padding = st.slider("Clear margin around shoe", min_value=5, max_value=20, value=12, step=1, format="%d%%")
    output_format = st.radio(
        "Image background / format", OUTPUT_FORMATS, index=OUTPUT_FORMATS.index("Smart Contrast background JPEG"),
        help="Smart Contrast looks at the shoe's upper colour AND sole colour. A dark shoe with a dark sole "
             "stays on white; a white sole gets a darker neutral grey so its edge stands out; an all-white shoe "
             "gets a mid grey. One background is chosen per shoe so its photos match. "
             "You can switch formats after processing without reprocessing."
    )
    soft_shadow = st.checkbox(
        "Soft shadow under the sole", value=True,
        help="Adds a soft grey shadow on the background under the shoe so it does not look like it is floating. "
             "Only the background is darkened; shoe pixels are not changed. Not added to transparent PNGs."
    )
    gap_minutes = st.slider("Suggest a new shoe after a capture-time gap", min_value=1, max_value=30, value=gap_default, step=1, format="%d minutes")
    st.caption("Capture-time grouping is only a suggestion. Always verify groups before processing.")
    st.divider()
    protect_details = st.checkbox(
        "Shoe-detail protection", value=True,
        help="Re-shows original shoe pixels the model clearly dropped (e.g. a white sole cut away, checked with a second "
             "model, or a hole punched in the upper) and hides small loose specks that are not attached to the shoe. "
             "Shoe trees and anything joined to the shoe are kept. It only changes which original pixels are visible; "
             "it never paints or reconstructs shoe pixels."
    )
    st.caption("Each shoe is centred and sized to fill the frame with the same margin. A shoe cut off at the photo edge is placed against the same edge of the canvas. Original RGB pixels are retained under the alpha mask; detail protection only adjusts that mask from evidence in the photo.")
    # Off by default at the owner's request (29 Nov 2026): no REVIEW labels and no
    # NEEDS_REVIEW folder; photos export normally. FAILED (real processing errors)
    # is always kept. The checks still run, so switching this on brings REVIEW back.
    quality_review = st.toggle(
        "Quality review", value=False,
        help="On: photos with a possible problem are marked REVIEW and exported to a NEEDS_REVIEW folder. "
             "Off: no REVIEW marks; every photo that processed is exported normally. FAILED photos are always shown."
    )

suggested, all_have_exif = suggest_groups(records, gap_minutes)
if "last_upload_signature" not in st.session_state or st.session_state.last_upload_signature != tuple(r["key"] for r in records):
    st.session_state.group_assignments = {r["key"]: g for r, g in suggested}
    st.session_state.processed = {}
    st.session_state.metadata_by_group = {}
    st.session_state.export_zip = None
    st.session_state.export_csv = None
    st.session_state.last_upload_signature = tuple(r["key"] for r in records)

st.subheader("2. Check and correct shoe groups")
if all_have_exif:
    st.success("Capture timestamps found for all photographs. They have been sorted chronologically and grouped using the selected time-gap suggestion.")
else:
    st.warning("Some photographs do not contain a usable camera capture timestamp. The app is keeping their selected upload order and initially placing them in one group. Please assign the correct group numbers manually.")

st.caption("Edit the Group number for each photograph. Give all photographs of the same shoe the same number. For example, use 1 for Shoe 1, 2 for Shoe 2, and so on.")

# Keep chronological order where all timestamps exist; otherwise keep the user's selection order.
display_records = [r for r, _ in suggested]
table_rows = []
for rec in display_records:
    captured_text = rec["captured"].strftime("%Y-%m-%d %H:%M:%S") if rec["captured"] else "Not available"
    table_rows.append({
        "Filename": rec["filename"],
        "Capture time": captured_text,
        "Group": int(st.session_state.group_assignments.get(rec["key"], 1)),
        "_key": rec["key"],
    })
group_df = pd.DataFrame(table_rows)
edited = st.data_editor(
    group_df[["Filename", "Capture time", "Group"]],
    hide_index=True,
    use_container_width=True,
    disabled=["Filename", "Capture time"],
    column_config={
        "Group": st.column_config.NumberColumn("Group", min_value=1, max_value=999, step=1, required=True)
    },
    key="shoe_group_editor"
)
for i, rec in enumerate(display_records):
    try:
        group_no = max(1, int(edited.iloc[i]["Group"]))
    except Exception:
        group_no = 1
    st.session_state.group_assignments[rec["key"]] = group_no

groups = sorted(set(st.session_state.group_assignments.get(r["key"], 1) for r in display_records))
group_to_records = {
    g: [r for r in display_records if st.session_state.group_assignments.get(r["key"], 1) == g]
    for g in groups
}
st.caption(f"Current grouping: {len(groups)} shoe group(s), {len(records)} photograph(s).")

st.subheader("3. Enter product details once per shoe")
for group_no in groups:
    group_records = group_to_records[group_no]
    group_key = str(group_no)
    with st.expander(f"Shoe Group {group_no} — {len(group_records)} photograph(s)", expanded=(len(groups) <= 3)):
        st.write(", ".join(r["filename"] for r in group_records))
        existing = st.session_state.metadata_by_group.get(group_key, {})
        with st.form(key=f"group_details_{group_key}"):
            c1, c2 = st.columns(2)
            with c1:
                sku = st.text_input("Product SKU", value=existing.get("sku", ""), key=f"sku_g_{group_key}")
                product_name = st.text_input("Product Name", value=existing.get("name", f"Shoe {group_no}"), key=f"name_g_{group_key}")
                size_system = st.selectbox("Size system", ["UK", "US", "EU"], index=["UK", "US", "EU"].index(existing.get("system", "UK")), key=f"system_g_{group_key}")
            with c2:
                shoe_size = st.text_input("Shoe Size", value=existing.get("size", ""), placeholder="e.g. 8, 9.5 or 42", key=f"size_g_{group_key}")
                price = st.text_input("Price", value=existing.get("price", ""), placeholder="e.g. 4500", key=f"price_g_{group_key}")
                conditions = ["New", "Like New", "Good", "Used"]
                condition = st.selectbox("Condition", conditions, index=conditions.index(existing.get("condition", "Good")), key=f"condition_g_{group_key}")
            if st.form_submit_button(f"Save details for Shoe {group_no}"):
                st.session_state.metadata_by_group[group_key] = {
                    "sku": sku.strip(), "name": product_name.strip(), "system": size_system,
                    "size": shoe_size.strip(), "price": price.strip(), "condition": condition
                }
                st.success(f"Details saved for Shoe {group_no}.")

st.subheader("4. Process all photographs")
missing_groups = [g for g in groups if str(g) not in st.session_state.metadata_by_group]
if missing_groups:
    st.info("Save product details for each shoe group before starting the batch.")
else:
    st.caption("All groups have saved product details. Processing will use the same background-removal settings for every photograph.")
if st.button("Process All Shoes", type="primary", disabled=bool(missing_groups)):
    progress = st.progress(0, text="Starting batch…")
    failures = []
    total = len(records)
    for index, rec in enumerate(display_records, start=1):
        key = rec["key"]
        try:
            with st.spinner(f"Processing {index} of {total}: {rec['filename']}"):
                src, processed, bounds, analysis = make_cutout(rec["raw"], padding, output_size, protect_details)
                alpha = analysis.pop("alpha", None)
                qc_src = analysis.pop("qc_src", None)
                work_factor = float(analysis.pop("work_factor", 1.0))
                work_size = analysis.pop("work_size", None)
                detail_report = analysis.pop("detail_report", None)
                detail_overlay = analysis.pop("detail_overlay", None)
                if alpha is None:
                    qc = {"status": QC_REVIEW, "reasons": ["Mask not available to the quality check."], "metrics": {}}
                else:
                    qc = run_quality_control(qc_src if qc_src is not None else np.array(src), alpha, analysis)
                # Large photo: the mask was found on a smaller copy and scaled up.
                if work_factor > UPSCALE_REVIEW_FACTOR and qc["status"] != QC_FAILED:
                    qc["reasons"].append(
                        f"Very large photo: the shoe outline was found on a {work_size[0]}x{work_size[1]} copy and scaled up "
                        f"{work_factor:.1f}x, so fine edges (laces, stitching, sole edge) may be a few pixels off. "
                        "Shoe pixels are from the full-size original. Check the edges closely.")
                    qc["status"] = QC_REVIEW
                # QC re-checks the exported mask; mask changes made by detail protection are
                # only known here, so their review flags are added explicitly.
                if isinstance(detail_report, dict) and "error" in detail_report:
                    qc["reasons"].append(f"Detail protection could not run ({detail_report['error']}); plain model mask used.")
                    if qc["status"] == QC_PASS:
                        qc["status"] = QC_REVIEW
                elif detail_report is not None:
                    for flag in detail_report.flags:
                        if flag.code in (sdg.RESTORED_DROPPED_PIXELS, sdg.INTERIOR_HOLE_RESTORED,
                                         sdg.DARK_TRIM_RESTORED, sdg.SOLE_RESCUED) and flag.severity == sdg.REVIEW:
                            qc["reasons"].append(flag.message)
                            if qc["status"] == QC_PASS:
                                qc["status"] = QC_REVIEW
            st.session_state.processed[key] = {
                "image": processed if qc["status"] != QC_FAILED else None,
                "filename": rec["filename"],
                "source_size": src.size,
                "bounds": bounds,
                "analysis": analysis,
                "group": st.session_state.group_assignments.get(key, 1),
                "qc": qc,
                "detail_report": detail_report,
                "detail_overlay": detail_overlay,
            }
            if qc["status"] == QC_FAILED:
                failures.append((rec["filename"], " ".join(qc["reasons"])))
        except Exception as exc:
            failures.append((rec["filename"], str(exc)))
            st.session_state.processed[key] = {
                "image": None,
                "filename": rec["filename"],
                "group": st.session_state.group_assignments.get(key, 1),
                "qc": {"status": QC_FAILED, "reasons": [f"Processing error: {exc}"], "metrics": {}},
            }
        gc.collect()  # free the previous photo's large arrays before the next one
        progress.progress(index / total, text=f"Processed {index} of {total}")
    if failures:
        st.error(f"{len(failures)} photograph(s) FAILED:")
        for filename, message in failures:
            st.write(f"- {filename}: {message}")
    else:
        st.success(f"All {total} photographs processed. Check the quality status of each one below.")
    st.rerun()

st.subheader("5. Review processed photographs")


def qc_of(result) -> dict:
    # Results made before quality control existed are treated as unchecked.
    q = result.get("qc") or {"status": QC_REVIEW, "reasons": ["Not quality-checked. Process again."], "metrics": {}}
    if not quality_review and q["status"] == QC_REVIEW:
        # Quality review switched off: show and export as a normal photo.
        # The stored result is untouched, so turning the switch on restores REVIEW.
        return {**q, "status": QC_PASS, "reasons": [], "review_hidden": True}
    return q


qc_counts = {QC_PASS: 0, QC_REVIEW: 0, QC_FAILED: 0}
status_rows = []
for rec in display_records:
    result = st.session_state.processed.get(rec["key"])
    if result:
        q = qc_of(result)
        qc_counts[q["status"]] += 1
        status_rows.append({
            "Status": f"{QC_ICON[q['status']]} {q['status']}",
            "Shoe Group": st.session_state.group_assignments.get(rec["key"], 1),
            "Filename": rec["filename"],
            "Notes": " | ".join(q["reasons"]),
        })
if status_rows and quality_review:
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{QC_ICON[QC_PASS]} PASS", qc_counts[QC_PASS], help=QC_MEANING[QC_PASS])
    m2.metric(f"{QC_ICON[QC_REVIEW]} REVIEW", qc_counts[QC_REVIEW], help=QC_MEANING[QC_REVIEW])
    m3.metric(f"{QC_ICON[QC_FAILED]} FAILED", qc_counts[QC_FAILED], help=QC_MEANING[QC_FAILED])
    st.caption("PASS means no obvious issue was found, not that the photo is approved. Every photo still needs a visual check; REVIEW photos need a careful one.")
    show_filter = st.radio("Show", ["All", "REVIEW and FAILED only"], horizontal=True, key="qc_filter")
elif status_rows:
    m1, m2 = st.columns(2)
    m1.metric(f"{QC_ICON[QC_PASS]} PASS", qc_counts[QC_PASS], help="Processed and ready to export.")
    m2.metric(f"{QC_ICON[QC_FAILED]} FAILED", qc_counts[QC_FAILED], help=QC_MEANING[QC_FAILED])
    st.caption("Quality review is off (see the sidebar). Look at each photo before you publish it.")
    show_filter = st.radio("Show", ["All", "FAILED only"], horizontal=True, key="qc_filter_basic")
if status_rows:
    if show_filter != "All":
        status_rows = [r for r in status_rows if not r["Status"].endswith(QC_PASS)]
    st.dataframe(pd.DataFrame(status_rows), hide_index=True, use_container_width=True)

smart_by_group = {
    g: smart_background_for([
        st.session_state.processed[r["key"]].get("analysis")
        for r in group_to_records[g] if r["key"] in st.session_state.processed
    ])
    for g in groups
}
processed_count = 0
for group_no in groups:
    group_records = group_to_records[group_no]
    smart_choice = smart_by_group[group_no]
    bg_name, bg_rgb = output_background(output_format, smart_choice)
    group_status = [qc_of(st.session_state.processed[r["key"]])["status"] for r in group_records if r["key"] in st.session_state.processed]
    worst = max(group_status, key=lambda x: QC_RANK[x]) if group_status else None
    label_icon = f"{QC_ICON[worst]} " if worst else ""
    with st.expander(f"{label_icon}Review Shoe {group_no} ({len(group_records)} photograph(s))", expanded=(worst in (QC_REVIEW, QC_FAILED))):
        if any(r["key"] in st.session_state.processed for r in group_records):
            if output_format == "Smart Contrast background JPEG":
                st.caption(f"Smart Contrast background: **{smart_choice['name']}**. {smart_choice['reason']}")
            warning = contrast_warning(bg_name, smart_choice) if quality_review else None
            if warning:
                st.warning(warning)
        for rec in group_records:
            result = st.session_state.processed.get(rec["key"])
            if not result:
                st.warning(f"Not processed: {rec['filename']}")
                continue
            processed_count += 1
            q = qc_of(result)
            c1, c2 = st.columns([1, 2])
            with c1:
                st.image(rec["raw"], caption=f"Original: {rec['filename']}", use_container_width=True)
            with c2:
                box = {QC_PASS: st.success, QC_REVIEW: st.warning, QC_FAILED: st.error}[q["status"]]
                meaning = "Processed." if q.get("review_hidden") or (not quality_review and q["status"] == QC_PASS) else QC_MEANING[q["status"]]
                box(f"**{QC_ICON[q['status']]} {q['status']}** — {meaning}"
                    + "".join(f"\n- {r}" for r in q["reasons"]))
                if result.get("image") is None:
                    continue
                preview = result["image"] if bg_rgb is None else studio_layout.compose(result["image"], bg_rgb, soft_shadow)
                st.image(preview, caption=f"Processed — Shoe {group_no} — {bg_name} background", use_container_width=True)
                analysis = result.get("analysis") or {}
                if "dominant_name" in analysis:
                    st.caption(
                        f"Detected shoe colour: **{analysis['dominant_name']}** ({analysis['dominant_hex']}) · "
                        f"near-white areas: {analysis['near_white_share']:.0%}"
                        + (f" · upper: **{analysis['upper_name']}** · sole: **{analysis['sole_name']}**"
                           if analysis.get("upper_name") and analysis.get("sole_name") else "")
                    )
                    if quality_review and analysis.get("blends_with_original_bg"):
                        st.warning(
                            "Parts of this shoe are close in colour to the original photo background "
                            f"(edge: {analysis['original_bg_blend_share']:.0%}, "
                            f"shoe colours: {analysis.get('original_bg_similar_colour_share', 0):.0%}). "
                            "Background removal is less reliable here: check edges, soles and laces closely."
                        )
                elif quality_review:
                    st.warning(f"Colour analysis unavailable: {analysis.get('error', 'not run')}. Check this photo manually.")
                if result.get("detail_overlay") is not None:
                    if st.checkbox("Show detail check overlay", key=f"overlay_{rec['key']}"):
                        st.image(result["detail_overlay"], use_container_width=True)
                        st.caption("Grey: removed as background. Cyan: original pixels re-shown by detail protection. "
                                   "Red: possible missing shoe part. Magenta: see-through areas inside the shoe. "
                                   "Orange: detached pieces kept. Yellow: low-contrast edge, backdrop-like or shadow area kept.")
                data, ext, mime = render_output(result["image"], bg_rgb, soft_shadow)
                st.download_button(
                    "Download this image",
                    data=data,
                    file_name=f"{safe_stem(rec['filename'])}.{ext}",
                    mime=mime,
                    key=f"single_{rec['key']}_{ext}"
                )

st.divider()
st.subheader("6. Export all shoes")
if processed_count == 0:
    st.info("Process photographs to enable batch export.")
else:
    # Only enable a complete export when every uploaded photograph has been processed and every group has details.
    all_processed = all(r["key"] in st.session_state.processed for r in display_records)
    missing_groups = [g for g in groups if str(g) not in st.session_state.metadata_by_group]
    if quality_review:
        st.caption("FAILED photos are left out of the ZIP but listed in the CSV. REVIEW photos are placed in a NEEDS_REVIEW subfolder of their shoe folder and marked in the CSV.")
    else:
        st.caption("FAILED photos are left out of the ZIP but listed in the CSV. All other photos go straight into their shoe folder.")
    if not all_processed:
        st.warning(f"{len(records) - processed_count} photograph(s) still need processing. You can retry Process All.")
    elif missing_groups:
        st.warning("Product details are missing for one or more shoe groups.")
    if st.button("Prepare ZIP + CSV", type="primary", disabled=(not all_processed or bool(missing_groups))):
        rows = []
        zip_buffer = io.BytesIO()
        used_names = set()
        with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rec in display_records:
                key = rec["key"]
                group_no = st.session_state.group_assignments.get(key, 1)
                meta = st.session_state.metadata_by_group[str(group_no)]
                result = st.session_state.processed[key]
                smart_choice = smart_by_group.get(group_no) or smart_background_for([result.get("analysis")])
                bg_name, bg_rgb = output_background(output_format, smart_choice)
                analysis = result.get("analysis") or {}
                q = qc_of(result)
                sku_or_name = safe_stem(meta.get("sku") or meta.get("name") or f"Shoe_{group_no}")
                image_stem = safe_stem(rec["filename"])
                if q["status"] == QC_FAILED or result.get("image") is None:
                    relative_path = ""  # FAILED: listed in the CSV, not exported
                else:
                    image_data, ext, _mime = render_output(result["image"], bg_rgb, soft_shadow)
                    image_filename = f"{image_stem}_{key.split('-')[0]}.{ext}"
                    folder = f"Shoe_{group_no:03d}_{sku_or_name}" + ("/NEEDS_REVIEW" if q["status"] == QC_REVIEW else "")
                    relative_path = f"{folder}/{image_filename}"
                    # Avoid duplicate paths even if camera filenames repeat.
                    if relative_path.lower() in used_names:
                        image_filename = f"{image_stem}_{key[:8]}.{ext}"
                        relative_path = f"{folder}/{image_filename}"
                    used_names.add(relative_path.lower())
                    zf.writestr(relative_path, image_data)
                rows.append({
                    "Product SKU": meta["sku"],
                    "Product Name": meta["name"],
                    "Size System": meta["system"],
                    "Shoe Size": meta["size"],
                    "Price": meta["price"],
                    "Condition": meta["condition"],
                    "Shoe Group": group_no,
                    "Original Image Filename": rec["filename"],
                    "Processed Image Path": relative_path,
                    "QC Status": q["status"],
                    "QC Notes": " | ".join(q["reasons"]),
                    "Detected Shoe Colour": analysis.get("dominant_name", "Unknown"),
                    "Output Background": bg_name,
                    "Background Contrast Warning": "Yes" if (contrast_warning(bg_name, smart_choice)
                                                             or analysis.get("blends_with_original_bg")
                                                             or "dominant_name" not in analysis) else "No",
                })
        csv_data = pd.DataFrame(rows).to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.session_state.export_zip = zip_buffer.getvalue()
        st.session_state.export_csv = csv_data
        st.success("Batch ZIP and CSV are ready.")

    if st.session_state.export_zip and st.session_state.export_csv:
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download all processed shoes (ZIP)",
                st.session_state.export_zip,
                file_name="Shoe_Photo_Studio_Batch.zip",
                mime="application/zip"
            )
        with d2:
            st.download_button(
                "Download combined product CSV",
                st.session_state.export_csv,
                file_name="Shoe_Product_Data_Batch.csv",
                mime="text/csv"
            )

st.divider()
st.caption(
    "Important: Background removal is model-based and can occasionally remove real shoe details or leave background fragments. "
    "Inspect every result before publishing. Grouping by capture time is a suggestion only. "
    "Original uploads are not modified. No generative shoe reconstruction is used: shoe pixels always come from the original photo."
)
