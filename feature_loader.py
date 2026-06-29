"""
feature_loader.py
=================
Image-only core for the PL feature-extraction app.

No JV.  The flow is:

    discover HZB_ML buckets  ->  load every PL image in each bucket
    ->  run the feature-extraction engine on each image
    ->  write ONE feature file per bucket (JSON + flattened CSV)
    ->  register that file inside the bucket's existing manifest
    ->  push the feature files + updated manifest back to NOMAD

Built on the lab toolkit (api_calls / nomad_data / nomad_manifest) and the
classical-CV engine in ``pl_defect_engine``.

Why a per-bucket file (not per-image): one ``ML-features_<ts>.json`` keeps the
bucket tidy, is trivial to reference from the manifest, and pairs with a single
``ML-features_<ts>.csv`` that is directly ML-ready (one row per image).  Each
image's entry is keyed by its ROI name so a single image's features are still
O(1) to find.  The manifest gets both a top-level ``feature_extraction``
registry and a per-pair ``features_ref`` pointer, so the file is findable from
either direction later.
"""

from __future__ import annotations

import csv
import io
import json
import os
import posixpath
import re
import sys
import types
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np

import utils

# --- soft ml_labeling shim (same approach as the loader) ------------------- #
if "ml_labeling" not in sys.modules:
    try:
        import ml_labeling  # noqa: F401
    except Exception:
        _shim = types.ModuleType("ml_labeling")
        _shim.profile_from_json = (
            lambda raw: json.loads(raw.decode("utf-8", "ignore"))
            if isinstance(raw, (bytes, bytearray)) else raw)
        _shim.validate_profile = (lambda p: (isinstance(p, dict) and bool(p.get("name")), ""))
        _shim.profile_to_json = (lambda obj, indent=2: json.dumps(obj, indent=indent, default=float))
        _shim.profile_filename = (lambda created_at=None: f"ML-lbl-prf-{created_at or 'p'}.json")
        sys.modules["ml_labeling"] = _shim

import nomad_data          # noqa: E402
import nomad_manifest      # noqa: E402
from pl_defect_engine import (  # noqa: E402
    DefectSegmenter, GridAnalyzer, FeatureExtractor, Visualizer,
    analyze_full, flatten_feature_map, to_gray_uint8,
)

URL_BASE = utils.URL_BASE
URL_API = utils.URL_API

# Identity shown in the UI ("filter / defect detector name").
ENGINE_NAME = "pl_defect_engine"
ENGINE_VERSION = "1.0"
DETECTOR_NAME = "CLAHE -> bilateral -> Otsu/sigma-hybrid -> morphology -> CC"
FEATURE_FORMAT = "roi-feature-map"

IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")

# --------------------------------------------------------------------------- #
#  Bucket location.
#  The ML buckets now live inside ONE known upload folder ("ml_workflow_assets")
#  rather than being scattered across batch uploads.  Discovery walks this
#  upload's raw tree and keeps the same ML_bucket*/ML-manifest*.json rule.
# --------------------------------------------------------------------------- #
ASSETS_UPLOAD_ID = "y1zbbHdUS5uRNzxRmTx1uw"
ASSETS_UPLOAD_NAME = "ml_workflow_assets"

# shared engine singletons (deterministic, reused across images)
_SEG = DefectSegmenter()
_GRID = GridAnalyzer()
_FEX = FeatureExtractor()


# =========================================================================== #
#  Auth
# =========================================================================== #
def current_token() -> str:
    return os.environ.get("NOMAD_CLIENT_ACCESS_TOKEN") or getattr(utils, "TOKEN", "") or ""


def auth_status():
    return (True, "signed in via NORTH") if current_token() \
        else (False, "no NORTH session token found")


# =========================================================================== #
#  Discovery + image enumeration
# =========================================================================== #
def discover_buckets(url: str, token: str,
                     upload_id: str = ASSETS_UPLOAD_ID,
                     source_label: str = ASSETS_UPLOAD_NAME,
                     diag: Optional[list] = None) -> List[dict]:
    """One descriptor per ``ML_bucket*/ML-manifest*.json`` inside a single
    known upload folder (default: the ``ml_workflow_assets`` upload).

    Same matching rule as the batch sweep — a manifest only qualifies if its
    name matches the manifest pattern *and* it lives inside an ``ML_bucket*``
    folder — just scoped to this one upload instead of walking batch uploads.
    Returns the identical descriptor shape so everything downstream is unchanged.
    """
    diag = diag if diag is not None else []
    src = source_label or upload_id
    out: List[dict] = []
    try:
        files = nomad_data.list_raw_files(url, token, upload_id, diag=diag)
    except Exception as e:
        diag.append(f"rawdir listing failed for {src} ({upload_id}): {e}")
        files = []
    diag.append(f"{len(files)} raw file(s) in {src}")
    for f in files:
        if (nomad_manifest.MANIFEST_RE.search(f["name"])
                and nomad_manifest.BUCKET_RE.search(f["path"])):
            out.append({
                "upload_id": upload_id,
                "source": src,
                "manifest_path": f["path"],
                "manifest_name": f["name"],
                "bucket_dir": posixpath.dirname(f["path"]),
                "label": f"{src} :: {f['path']}",
            })
    out.sort(key=lambda d: d["manifest_path"])
    diag.append(f"=> {len(out)} ML bucket manifest(s) found in {src}")
    return out


def _is_image(name: str) -> bool:
    return name.lower().endswith(IMAGE_EXTS)


def iter_bucket_images(url: str, token: str, desc: dict, manifest) -> List[dict]:
    """Every PL image belonging to a bucket.

    Primary source: the manifest's ROI entries (so ROI name / device id /
    geometry come along).  Fallback: any image file physically in the bucket
    that the manifest didn't list.
    """
    bucket_dir = desc.get("bucket_dir", "")
    out: List[dict] = []
    seen = set()

    # 1) images named in the manifest pairs
    for pr in nomad_manifest.iter_pairs(manifest):
        roi = pr.get("roi_file")
        if not roi or not _is_image(roi):
            continue
        path = nomad_manifest.resolve_in_bucket(bucket_dir, roi)
        if path in seen:
            continue
        seen.add(path)
        out.append({
            "roi_name": posixpath.basename(roi),
            "roi_file": roi,
            "roi_path": path,
            "device_id": pr.get("device_id"),
            "geometry": pr.get("geometry"),
            "raw": pr.get("raw") or {},
        })

    # 2) any other image files in the bucket folder
    try:
        for f in nomad_data.list_raw_files(url, token, desc["upload_id"], path=bucket_dir or ""):
            if not _is_image(f["name"]):
                continue
            # skip masks / overlays — they are not device ROIs
            if re.search(r"(mask|overlay)", f["name"], re.IGNORECASE):
                continue
            if f["path"] in seen:
                continue
            seen.add(f["path"])
            out.append({
                "roi_name": f["name"], "roi_file": f["name"], "roi_path": f["path"],
                "device_id": None, "geometry": None, "raw": {},
            })
    except Exception:
        pass

    out.sort(key=lambda d: d["roi_name"])
    return out


# =========================================================================== #
#  Image decode + analysis
# =========================================================================== #
def decode_image(raw: Optional[bytes]) -> Optional[np.ndarray]:
    if not raw:
        return None
    try:
        from PIL import Image
        return np.array(Image.open(io.BytesIO(raw)))
    except Exception:
        pass
    try:
        import tifffile
        return tifffile.imread(io.BytesIO(raw))
    except Exception:
        return None


def analyze(arr, image_id: str):
    """Run the engine once; return (feature_map, gray, mask, labels, grid)."""
    return analyze_full(arr, image_id=image_id, segmenter=_SEG, grid=_GRID, extractor=_FEX)


# =========================================================================== #
#  Load + extract (the main load step)
# =========================================================================== #
def load_and_extract(url: str, token: str, descs: List[dict],
                     *, progress: Optional[Callable[[int, int, str], None]] = None,
                     diag: Optional[list] = None,
                     keep_arrays: bool = True) -> Dict[str, Any]:
    """Load every image in every bucket and extract features.

    Returns ``{datasets, images, by_bucket}`` where each image record holds the
    nested ``feature_map``, the flattened ``flat`` dict, and (if *keep_arrays*)
    the decoded ``arr`` + segmentation ``mask`` / ``labels`` / ``grid`` so the
    slider can draw overlays without recomputing.
    """
    diag = diag if diag is not None else []
    datasets: List[dict] = []
    images: List[dict] = []
    by_bucket: Dict[int, List[int]] = {}

    n = len(descs)
    for ds_idx, desc in enumerate(descs):
        src = desc.get("source", desc.get("label", f"ds{ds_idx}"))
        uid = desc["upload_id"]
        if progress:
            progress(ds_idx, n, str(src))
        try:
            manifest = nomad_manifest.load_manifest(url, token, uid, desc["manifest_path"])
        except Exception as e:
            diag.append(f"[{src}] manifest load failed: {e}")
            continue
        datasets.append({**desc, "manifest": manifest})
        cur_ds = len(datasets) - 1

        imgs = iter_bucket_images(url, token, desc, manifest)
        diag.append(f"[{src}] {len(imgs)} image(s) in bucket")
        by_bucket[cur_ds] = []

        for im in imgs:
            arr = None
            try:
                arr = decode_image(nomad_manifest.fetch_file(url, token, uid, im["roi_path"]))
            except Exception as e:
                diag.append(f"[{src}] image fetch failed {im['roi_name']}: {e}")

            fm, gray, mask, labels, grid = analyze(arr, im["roi_name"])
            flat = flatten_feature_map(fm)

            rec = {
                "ds_idx": cur_ds, "source": src, "batch": src,
                "upload_id": uid, "bucket_dir": desc.get("bucket_dir", ""),
                "roi_name": im["roi_name"], "roi_file": im["roi_file"],
                "roi_path": im["roi_path"], "device_id": im.get("device_id"),
                "geometry": im.get("geometry"),
                "engine": ENGINE_NAME, "engine_version": ENGINE_VERSION,
                "detector": DETECTOR_NAME,
                "feature_map": fm, "flat": flat,
                "readable": arr is not None,
            }
            if keep_arrays:
                rec["arr"] = arr
                rec["_gray"] = gray
                rec["_mask"] = mask
                rec["_labels"] = labels
                rec["_grid"] = grid
            by_bucket[cur_ds].append(len(images))
            images.append(rec)

    if progress:
        progress(n, n, "done")
    diag.append(f"=> extracted features for {len(images)} image(s) "
                f"across {len(datasets)} bucket(s)")
    return {"datasets": datasets, "images": images, "by_bucket": by_bucket}


# =========================================================================== #
#  Feature file building (JSON + CSV)
# =========================================================================== #
def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def build_feature_files(bucket_desc: dict, image_recs: List[dict],
                        ts: Optional[str] = None):
    """Build the per-bucket JSON + CSV bytes and the manifest registry block.

    Returns ``(json_name, json_bytes, csv_name, csv_bytes, registry)``; file
    names are bucket-relative basenames.
    """
    ts = ts or _timestamp()
    src = bucket_desc.get("source", "")
    json_name = f"ML-features_{ts}.json"
    csv_name = f"ML-features_{ts}.csv"

    images_json = []
    for r in image_recs:
        fm = dict(r["feature_map"])
        fm["roi_name"] = r["roi_name"]
        fm["device_id"] = r.get("device_id")
        images_json.append(fm)

    doc = {
        "format": FEATURE_FORMAT, "version": 1,
        "engine": ENGINE_NAME, "engine_version": ENGINE_VERSION,
        "detector": DETECTOR_NAME,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "batch": src, "bucket_dir": bucket_desc.get("bucket_dir", ""),
        "n_images": len(image_recs),
        "images": images_json,
    }
    json_bytes = json.dumps(doc, indent=2, default=_jsonify).encode("utf-8")

    # flattened CSV: one row per image
    rows = [{"roi_name": r["roi_name"], "device_id": r.get("device_id") or "",
             **r["flat"]} for r in image_recs]
    cols = ["roi_name", "device_id"]
    if rows:
        cols += [k for k in rows[0] if k not in ("roi_name", "device_id")]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for row in rows:
        w.writerow({k: row.get(k, "") for k in cols})
    csv_bytes = buf.getvalue().encode("utf-8")

    registry = {
        "engine": ENGINE_NAME, "engine_version": ENGINE_VERSION,
        "detector": DETECTOR_NAME,
        "created": doc["created"],
        "features_json": json_name, "features_csv": csv_name,
        "n_images": len(image_recs),
        "index": {r["roi_name"]: {"file": json_name, "key": r["roi_name"]}
                  for r in image_recs},
    }
    return json_name, json_bytes, csv_name, csv_bytes, registry


def _jsonify(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return float(o)


def register_in_manifest(manifest, registry: dict, image_recs: List[dict]):
    """Return a copy of *manifest* with the feature file registered.

    Adds a top-level ``feature_extraction`` block AND, where the manifest uses
    the roi-jv-bucket layout, a ``features_ref`` pointer on each matching pair
    so an image's features are findable from the pair too.
    """
    import copy
    m = copy.deepcopy(manifest) if isinstance(manifest, dict) else {"records": list(manifest)}
    m["feature_extraction"] = registry

    by_roi = {posixpath.basename(r["roi_file"]): r["roi_name"] for r in image_recs}
    jname = registry["features_json"]

    if isinstance(m, dict) and isinstance(m.get("bucket"), dict):
        for bundle in m["bucket"].get("bundles", []) or []:
            for pr in bundle.get("pairs", []) or []:
                roi = pr.get("roi_tiff") or pr.get("roi_file") or pr.get("roi")
                key = by_roi.get(posixpath.basename(roi)) if roi else None
                if key:
                    pr["features_ref"] = {"file": jname, "key": key}
    return m


# =========================================================================== #
#  Persist: write feature files into the bucket + push updated manifest
# =========================================================================== #
def persist_bucket(url: str, token: str, dataset: dict, image_recs: List[dict],
                   *, process: bool = True, out_widget=None,
                   ts: Optional[str] = None) -> dict:
    """Write the feature JSON/CSV into the bucket and update its manifest.

    *dataset* is one entry of ``load_and_extract(...)['datasets']`` (carries the
    descriptor fields + the loaded ``manifest``).  Returns a small summary.
    """
    bucket_dir = dataset.get("bucket_dir", "")
    uid = dataset["upload_id"]
    manifest_path = dataset["manifest_path"]

    jname, jbytes, cname, cbytes, registry = build_feature_files(dataset, image_recs, ts=ts)
    new_manifest = register_in_manifest(dataset.get("manifest", {}), registry, image_recs)

    # bucket-relative -> upload-root-relative paths so files land in the bucket
    def in_bucket(name):
        return posixpath.join(bucket_dir, name) if bucket_dir else name

    extra = {in_bucket(jname): jbytes, in_bucket(cname): cbytes}
    nomad_manifest.push_manifest(url, token, uid, manifest_path, new_manifest,
                                 extra_files=extra, out_widget=out_widget)
    return {"features_json": in_bucket(jname), "features_csv": in_bucket(cname),
            "n_images": len(image_recs), "manifest_path": manifest_path,
            "upload_id": uid, "source": dataset.get("source")}


def persist_all(url: str, token: str, loaded: dict, *, process: bool = True,
                out_widget=None) -> List[dict]:
    """Persist every bucket from a :func:`load_and_extract` result."""
    ts = _timestamp()
    summaries = []
    for ds_idx, dataset in enumerate(loaded["datasets"]):
        recs = [loaded["images"][i] for i in loaded["by_bucket"].get(ds_idx, [])]
        if not recs:
            continue
        summaries.append(persist_bucket(url, token, dataset, recs,
                                        process=process, out_widget=out_widget, ts=ts))
    return summaries


# =========================================================================== #
#  Slider rendering — overlay panel + info for one image
# =========================================================================== #
def render_panel_png(rec: dict, max_px: int = 720) -> bytes:
    """Render the original | mask overlay | detected defects | grid heatmap
    panel for one image record to PNG bytes.  Falls back to a 'not readable'
    placeholder if the image was missing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gray = rec.get("_gray")
    if gray is None:
        gray = to_gray_uint8(rec.get("arr"))
    if gray is None:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "image not readable", ha="center", va="center")
        ax.axis("off")
    else:
        mask = rec.get("_mask")
        labels = rec.get("_labels")
        grid = rec.get("_grid") or rec["feature_map"].get("grid_3x3", {})
        if mask is None or labels is None:
            _, gray, mask, labels, grid = analyze(rec.get("arr"), rec["roi_name"])
        fig = Visualizer.panels(gray, mask, labels, grid)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def image_info(rec: dict) -> dict:
    """Compact dict of the facts the slider shows under an image."""
    s = rec["feature_map"].get("summary", {})
    return {
        "roi_name": rec["roi_name"],
        "batch": rec.get("batch") or rec.get("source"),
        "bucket": rec.get("bucket_dir"),
        "device_id": rec.get("device_id"),
        "detector": rec.get("detector"),
        "engine": f"{rec.get('engine')} v{rec.get('engine_version')}",
        "n_defects": s.get("count"),
        "n_active_blocks": rec["feature_map"].get("n_active_blocks"),
        "total_area_pct": s.get("total_area_pct"),
        "mean_circularity": s.get("mean_circularity"),
        "readable": rec.get("readable", False),
    }


# =========================================================================== #
#  One-call convenience
# =========================================================================== #
def load_images(url: str = URL_API, token: Optional[str] = None,
                upload_id: str = ASSETS_UPLOAD_ID,
                source_label: str = ASSETS_UPLOAD_NAME,
                progress: Optional[Callable[[int, int, str], None]] = None) -> dict:
    token = token or current_token()
    diag: List[str] = []
    descs = discover_buckets(url, token, upload_id=upload_id,
                             source_label=source_label, diag=diag)
    loaded = load_and_extract(url, token, descs, progress=progress, diag=diag)
    loaded["diag"] = diag
    return loaded


__all__ = [
    "current_token", "auth_status", "ENGINE_NAME", "DETECTOR_NAME",
    "discover_buckets", "iter_bucket_images", "decode_image", "analyze",
    "load_and_extract", "load_images",
    "build_feature_files", "register_in_manifest", "persist_bucket", "persist_all",
    "render_panel_png", "image_info",
]
