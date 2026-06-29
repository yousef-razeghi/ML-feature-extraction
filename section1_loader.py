"""
section1_loader.py
==================
Section 1 (Load data) of the NOMAD NORTH PL/JV app.

From "user is signed into NORTH and presses **Load dataset**" to an in-memory
list of per-device records — each carrying JV metrics + image features + raw
curves — ready for the scatter viewer.  Implements the contract in
SECTION1_dataset_load_PROMPT.md, built on the lab's existing toolkit:

    api_calls / utils / nomad_data / nomad_manifest   (NOMAD + manifest layer)
    pl_defect_engine.extract_image_features           (the §7 image hook)

The discovery sweep (§2), manifest format handling (§3) and raw retrieval are
already provided by ``nomad_manifest`` / ``nomad_data``; this module adds the
pieces those don't cover: token auth (§1), the JV ``.txt`` parser (§4), record
building wired to the image engine (§5–7), the ``build()`` orchestrator, and
the post-build profile/label loading (§8).

Nothing here implements the scatter UI or labeling — downstream consumes the
returned ``samples`` / ``pairs`` / ``mother_store`` unchanged.
"""

from __future__ import annotations

import io
import os
import posixpath
import re
import sys
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import utils

# --------------------------------------------------------------------------- #
#  Soft dependency: nomad_manifest imports `ml_labeling` at module top.  On
#  NORTH that module exists; in a bare kernel we inject a permissive in-memory
#  shim so the loader still runs (profile validation just becomes lenient).
#  This never overwrites a real ml_labeling on disk.
# --------------------------------------------------------------------------- #
if "ml_labeling" not in sys.modules:
    try:
        import ml_labeling  # noqa: F401  (real toolkit module if present)
    except Exception:
        import json as _json
        _shim = types.ModuleType("ml_labeling")
        _shim.profile_from_json = (
            lambda raw: _json.loads(raw.decode("utf-8", "ignore"))
            if isinstance(raw, (bytes, bytearray)) else raw)
        _shim.validate_profile = (
            lambda prof: (isinstance(prof, dict) and bool(prof.get("name")), ""))
        _shim.profile_to_json = (
            lambda obj, indent=2: _json.dumps(obj, indent=indent, default=float))
        _shim.profile_filename = (
            lambda created_at=None: f"ML-lbl-prf-{created_at or 'profile'}.json")
        sys.modules["ml_labeling"] = _shim

import nomad_manifest  # noqa: E402  (after the shim is guaranteed importable)

# Image feature engine (§7 hook).
from pl_defect_engine import extract_image_features, make_thumbnail_b64  # noqa: E402

URL_BASE = utils.URL_BASE
URL_API = utils.URL_API


# =========================================================================== #
#  §1  Authentication — token from the NORTH environment, never pasted
# =========================================================================== #
def current_token() -> str:
    """Return the NORTH personal access token.

    NORTH injects it into the process env; fall back to the module constant in
    ``utils`` if present.  Never prompts.
    """
    tok = os.environ.get("NOMAD_CLIENT_ACCESS_TOKEN")
    if tok:
        return tok
    return getattr(utils, "TOKEN", "") or ""


def auth_status() -> Tuple[bool, str]:
    """(has_token, human message) for the status badge."""
    tok = current_token()
    if tok:
        return True, "signed in via NORTH"
    return False, "no NORTH session token found"


# =========================================================================== #
#  Substrate grid (6×4 = 24 devices).  Passed into build() so position logic
#  stays consistent with the rest of the app; sensible defaults provided here.
# =========================================================================== #
# Device ids look like "<quadrant>-<letter>" (e.g. "1-a"), quadrant 1..4,
# letter a..f -> 24 positions on a 6×4 substrate.
GRID_LETTERS = "abcdef"
GRID_QUADRANTS = ("1", "2", "3", "4")
GRID_POSITIONS = frozenset(f"{q}-{l}" for q in GRID_QUADRANTS for l in GRID_LETTERS)

_POS_RE = re.compile(r"([1-4])\s*[-_]\s*([a-fA-F])")
_CN_RE = re.compile(r"\bC[-_]?(\d+)\b", re.IGNORECASE)


def device_pos(name: Optional[str]) -> Optional[str]:
    """Parse a substrate position from a device id or file name.

    Recognises the ``<quadrant>-<letter>`` form (``1-a``) and the ``C-N`` token
    used in JV file names.  Returns a normalised position string, or ``None``.
    """
    if not name:
        return None
    s = str(name)
    m = _POS_RE.search(s)
    if m:
        return f"{m.group(1)}-{m.group(2).lower()}"
    m = _CN_RE.search(s)
    if m:
        return f"C-{m.group(1)}"
    return None


def _device_letter(device_id: Optional[str]) -> Optional[str]:
    """The a..f letter of a device (for picking columns in a group JV file)."""
    if not device_id:
        return None
    m = re.search(r"[-_]([a-fA-F])\b", str(device_id))
    if m:
        return m.group(1).lower()
    m = re.fullmatch(r"\s*([a-fA-F])\s*", str(device_id))
    return m.group(1).lower() if m else None


# =========================================================================== #
#  §4  JV .txt parser
# =========================================================================== #
# header label (prefix, case-insensitive, _/space-insensitive) -> canonical key
_JV_LABELS: List[Tuple[str, str]] = [
    ("j sc", "Jsc"), ("v oc", "Voc"), ("fill factor", "FF"),
    ("efficiency", "PCE"), ("p mpp", "Pmpp"), ("j mpp", "Jmpp"),
    ("u mpp", "Vmpp"), ("v mpp", "Vmpp"), ("r ser", "Rs"), ("r par", "Rsh"),
]
_FLOAT_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])")
_UNIT_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")        # bracketed unit groups


def _norm_label(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip().lower()


def _parse_floats(s: str) -> List[float]:
    # Strip bracketed units first so digits inside e.g. "[mA/cm^2]" are not
    # mistaken for values.
    return [float(x) for x in _FLOAT_RE.findall(_UNIT_RE.sub(" ", s))]


def _split_header_and_table(jv_text: str):
    """Split raw text into (header_lines, table_rows).

    A row is a "table" row if it has >=3 numeric tokens and *no* alphabetic
    label; everything else with at least one number+label is a header line.
    Unit-only rows (``[V] [mA/cm2] ...``) are skipped (their bracketed tokens
    are not parsed as floats).
    """
    header, table = [], []
    for raw in jv_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        cleaned = _UNIT_RE.sub(" ", line)            # drop bracketed units first
        nums = [float(x) for x in _FLOAT_RE.findall(cleaned)]
        # Strip the numeric part to see if any real label text remains.
        label_part = _FLOAT_RE.sub("", cleaned).strip(" \t;,")
        has_alpha = bool(re.search(r"[A-Za-z]", label_part))
        if len(nums) >= 3 and not has_alpha:
            table.append(nums)
        elif nums and has_alpha:
            header.append((label_part, nums))
    return header, table


def _header_metrics(header) -> Dict[str, Tuple[float, Optional[float]]]:
    """Map header lines to ``{canonical: (rev, for|None)}`` (first prefix win)."""
    out: Dict[str, Tuple[float, Optional[float]]] = {}
    for label_part, nums in header:
        norm = _norm_label(label_part)
        for key, canon in _JV_LABELS:
            if norm.startswith(key) and canon not in out:
                rev = nums[0]
                fwd = nums[1] if len(nums) > 1 else None
                out[canon] = (rev, fwd)
                break
    return out


def _curve_columns(table, device_letter: Optional[str]):
    """From the numeric table, return ``(V, J_rev, J_for)`` arrays.

    Single-device file  -> columns (V, c_rev, c_for).
    Group file (1 V + 12 J = 6 devices × rev/for) -> pick the device's two
    columns by letter (a->cols 1,2 ; b->3,4 ; ... interleaved rev/for).
    """
    if not table:
        return np.array([]), np.array([]), np.array([])
    width = min(len(r) for r in table)
    arr = np.array([r[:width] for r in table], dtype=float)
    V = arr[:, 0]
    if width >= 13:  # group file
        idx = GRID_LETTERS.index(device_letter) if device_letter in GRID_LETTERS else 0
        c_rev, c_for = 1 + 2 * idx, 2 + 2 * idx
        if c_for >= width:
            c_rev, c_for = 1, 2
        return V, arr[:, c_rev], arr[:, c_for]
    # single device: V, rev, for  (forward optional)
    J_rev = arr[:, 1]
    J_for = arr[:, 2] if width >= 3 else arr[:, 1]
    return V, J_rev, J_for


# -- curve-derived metrics (backfill) --------------------------------------- #
def _interp_jsc(V, J):
    """J at V=0 by linear interpolation (signed)."""
    if len(V) < 2:
        return float("nan")
    order = np.argsort(V)
    return float(np.interp(0.0, V[order], J[order]))


def _zero_cross_voc(V, J):
    """Voltage where J crosses zero (first sign change), interpolated."""
    if len(V) < 2:
        return float("nan")
    order = np.argsort(V)
    Vs, Js = V[order], J[order]
    sign = np.sign(Js)
    for i in range(len(Js) - 1):
        if sign[i] == 0:
            return float(Vs[i])
        if sign[i] * sign[i + 1] < 0:
            t = Js[i] / (Js[i] - Js[i + 1])
            return float(Vs[i] + t * (Vs[i + 1] - Vs[i]))
    return float("nan")


def _curve_metrics(V, J, intensity=100.0):
    """Compute (Jsc, Voc, FF, PCE, Pmpp, Vmpp, Jmpp) from one J-V curve.

    Power generated = -V*J (cell delivers in the 4th quadrant: V>0, J<0).
    Intensity defaults to 100 mW/cm².
    """
    out = {k: float("nan") for k in ("Jsc", "Voc", "FF", "PCE", "Pmpp", "Vmpp", "Jmpp")}
    if len(V) < 2:
        return out
    jsc = _interp_jsc(V, J)
    voc = _zero_cross_voc(V, J)
    out["Jsc"], out["Voc"] = jsc, voc
    power = -(V * J)                              # mW/cm² where positive=generated
    # restrict MPP search to the generating quadrant
    mask = (V >= 0) & (power > 0)
    if mask.any():
        k = int(np.argmax(np.where(mask, power, -np.inf)))
        pmpp, vmpp, jmpp = float(power[k]), float(V[k]), float(J[k])
        out["Pmpp"], out["Vmpp"], out["Jmpp"] = pmpp, vmpp, jmpp
        denom = abs(voc) * abs(jsc)
        out["FF"] = float(100.0 * pmpp / denom) if denom > 1e-9 else float("nan")
        out["PCE"] = float(100.0 * pmpp / intensity)
    return out


def parse_jv_device(jv_text: str, filename: str = "",
                    roi_device: Optional[str] = None) -> Dict[str, Any]:
    """Parse one JV ``.txt`` into per-device header metrics + curves.

    Returns header ``*_rev`` / ``*_for``, curve ``*_calc_rev`` / ``*_calc_for``
    (Jsc/Voc/FF/PCE/Vmpp/Jmpp/Pmpp), and ``V_arr`` / ``J_rev_arr`` /
    ``J_for_arr``.  Missing header metrics are backfilled from the curve.
    """
    out: Dict[str, Any] = {}
    header, table = _split_header_and_table(jv_text or "")
    hm = _header_metrics(header)

    letter = _device_letter(roi_device) or _device_letter(device_pos(filename)) \
        or _device_letter(filename)
    V, J_rev, J_for = _curve_columns(table, letter)
    out["V_arr"] = [float(x) for x in V]
    out["J_rev_arr"] = [float(x) for x in J_rev]
    out["J_for_arr"] = [float(x) for x in J_for]

    # header metrics (rev/for)
    for canon, (rev, fwd) in hm.items():
        out[f"{canon}_rev"] = float(rev)
        out[f"{canon}_for"] = float(fwd) if fwd is not None else float(rev)
    if "Jsc" in hm:
        out["Jsc_abs_rev"] = abs(out["Jsc_rev"])
        out["Jsc_abs_for"] = abs(out["Jsc_for"])

    # curve-computed metrics
    cm_rev = _curve_metrics(V, J_rev)
    cm_for = _curve_metrics(V, J_for)
    for canon in ("Jsc", "Voc", "FF", "PCE", "Vmpp", "Jmpp"):
        out[f"{canon}_calc_rev"] = cm_rev[canon]
        out[f"{canon}_calc_for"] = cm_for[canon]

    # backfill any header metric absent but present on the curve
    for canon in ("Jsc", "Voc", "FF", "PCE", "Pmpp", "Vmpp", "Jmpp"):
        if f"{canon}_rev" not in out and canon in cm_rev:
            out[f"{canon}_rev"] = cm_rev[canon]
            out[f"{canon}_for"] = cm_for[canon]
    if "Jsc_abs_rev" not in out and out.get("Jsc_rev") == out.get("Jsc_rev"):
        out["Jsc_abs_rev"] = abs(out["Jsc_rev"])
        out["Jsc_abs_for"] = abs(out.get("Jsc_for", out["Jsc_rev"]))
    return out


# =========================================================================== #
#  ROI image decode
# =========================================================================== #
def decode_roi(roi_bytes: Optional[bytes]) -> Optional[np.ndarray]:
    """Decode TIFF/PNG/… bytes to a numpy array.  None on failure/missing."""
    if not roi_bytes:
        return None
    try:
        from PIL import Image
        return np.array(Image.open(io.BytesIO(roi_bytes)))
    except Exception:
        pass
    try:
        import tifffile
        return tifffile.imread(io.BytesIO(roi_bytes))
    except Exception:
        return None


# =========================================================================== #
#  §6  Record building (what the scatter consumes) + §7 image hook
# =========================================================================== #
def _avg_best(rev, fwd, maximize=True):
    vals = [v for v in (rev, fwd) if v == v]          # drop NaN
    if not vals:
        return float("nan"), float("nan")
    avg = float(np.mean(vals))
    best = float(max(vals) if maximize else min(vals))
    return avg, best


def build_record(source, ds_idx, device_id, roi_name, jv_name,
                 roi_arr, jv_dev, *, geometry=None) -> Dict[str, Any]:
    """Assemble one per-device record (Doc 1 §6) and merge image features (§7)."""
    rec: Dict[str, Any] = {
        # identity
        "batch": source, "mother_id": source, "mother": source, "source": source,
        "ds_idx": ds_idx, "device_id": device_id,
        "roi_name": roi_name, "jv_name": jv_name,
    }
    # JV header + curve metrics + raw curves
    rec.update(jv_dev or {})

    # derived JV aggregates
    rec["hysteresis"] = (rec.get("PCE_rev", float("nan"))
                         - rec.get("PCE_for", float("nan")))
    pce_avg = np.nanmean([rec.get("PCE_rev", np.nan), rec.get("PCE_for", np.nan)])
    rec["hysteresis_norm"] = (float(rec["hysteresis"] / pce_avg)
                              if pce_avg and pce_avg == pce_avg and abs(pce_avg) > 1e-9
                              else float("nan"))
    for base, maximize in (("PCE", True), ("FF", True), ("Voc", True),
                           ("Jsc_abs", True)):
        avg, best = _avg_best(rec.get(f"{base}_rev", float("nan")),
                              rec.get(f"{base}_for", float("nan")), maximize)
        rec[f"{base}_avg"] = avg
        rec[f"{base}_best"] = best

    # >>> §7 IMAGE FEATURE HOOK <<<
    feats = extract_image_features(roi_arr, device_id=device_id,
                                   roi_name=roi_name, geometry=geometry,
                                   jv_dev=jv_dev)
    rec.update(feats)                                  # merge engine features
    rec["roi_thumb"] = make_thumbnail_b64(roi_arr)     # hover/export preview
    return rec


def metrics6(record: Dict[str, Any]) -> Dict[str, float]:
    """Map a record to the six canonical labeling metrics.

    Preference order per metric: header rev -> header for -> curve calc.
    """
    def pick(*keys):
        for k in keys:
            v = record.get(k)
            if v is not None and v == v:
                return float(v)
        return float("nan")

    return {
        "jsc": pick("Jsc_abs_rev", "Jsc_abs_for", "Jsc_calc_rev", "Jsc_calc_for"),
        "voc": pick("Voc_rev", "Voc_for", "Voc_calc_rev", "Voc_calc_for"),
        "ff":  pick("FF_rev", "FF_for", "FF_calc_rev", "FF_calc_for"),
        "pce": pick("PCE_rev", "PCE_for", "PCE_calc_rev", "PCE_calc_for"),
        "rs":  pick("Rs_rev", "Rs_for"),
        "rsh": pick("Rsh_rev", "Rsh_for"),
    }


# =========================================================================== #
#  §5  Retrieval + record building orchestrator
# =========================================================================== #
def build(url: str, token: str, descs: List[dict],
          device_pos: Callable[[str], Optional[str]] = device_pos,
          grid_positions=GRID_POSITIONS,
          *, progress: Optional[Callable[[int, int, str], None]] = None,
          diag: Optional[list] = None) -> Dict[str, Any]:
    """Load every descriptor's manifest, retrieve + build one record per pair.

    Returns ``{datasets, samples, mother_store, pairs}`` (Doc 1 §5 contract).
    One bad file never aborts the run — it is logged into *diag* and skipped.
    """
    diag = diag if diag is not None else []
    datasets: List[dict] = []
    samples: List[dict] = []
    pairs: List[dict] = []
    mother_store: Dict[str, dict] = {}

    grid_positions = set(grid_positions or [])

    n = len(descs)
    for ds_idx, desc in enumerate(descs):
        src = desc.get("source", desc.get("label", f"ds{ds_idx}"))
        uid = desc["upload_id"]
        bucket_dir = desc.get("bucket_dir", "")
        if progress:
            progress(ds_idx, n, str(src))

        # --- load manifest ------------------------------------------------
        try:
            manifest = nomad_manifest.load_manifest(url, token, uid,
                                                    desc["manifest_path"])
        except Exception as e:
            diag.append(f"[{src}] manifest load failed: {e}")
            continue
        datasets.append({**desc, "manifest": manifest})

        # --- overlay / mother image (once per dataset) --------------------
        if src not in mother_store:
            overlay_path = None
            mb64 = ""
            try:
                mi = (manifest.get("mother_image") or {}) if isinstance(manifest, dict) else {}
                cand = mi.get("overlay_png") or mi.get("raw_path") or manifest.get("mask")
                if cand:
                    overlay_path = nomad_manifest.resolve_in_bucket(bucket_dir, cand)
                if not overlay_path:
                    overlay_path = nomad_manifest.find_bucket_overlay(url, token, uid, bucket_dir)
                if overlay_path:
                    import base64
                    ob = nomad_manifest.fetch_file(url, token, uid, overlay_path)
                    mb64 = base64.b64encode(ob).decode("ascii")
            except Exception as e:
                diag.append(f"[{src}] overlay fetch failed: {e}")
            mother_store[src] = {"mask_b64": mb64, "overlay_path": overlay_path,
                                 "upload_id": uid}

        # --- per-pair retrieval + build -----------------------------------
        seq = 0
        for pr in nomad_manifest.iter_pairs(manifest):
            seq += 1
            roi_file = pr.get("roi_file")
            jv_file = pr.get("jv_file")
            mask_file = pr.get("mask_file")
            raw_pair = pr.get("raw") or {}

            jv_path = nomad_manifest.resolve_in_bucket(bucket_dir, jv_file) if jv_file else None
            roi_path = nomad_manifest.resolve_in_bucket(bucket_dir, roi_file) if roi_file else None

            # JV text (required for a JV point)
            jv_text = ""
            if jv_path:
                try:
                    jv_text = nomad_manifest.fetch_file(url, token, uid, jv_path) \
                        .decode("utf-8", errors="ignore")
                except Exception as e:
                    diag.append(f"[{src}] JV fetch failed {jv_file}: {e}")

            # ROI image (optional — record survives without it)
            roi_arr = None
            if roi_path:
                try:
                    roi_arr = decode_roi(nomad_manifest.fetch_file(url, token, uid, roi_path))
                except Exception as e:
                    diag.append(f"[{src}] ROI fetch failed {roi_file}: {e}")

            # substrate position
            man_dev = pr.get("device_id")
            if man_dev and str(man_dev) in grid_positions:
                pos = str(man_dev)
            else:
                pos = device_pos(roi_file or "") or device_pos(jv_file or "") \
                    or (str(man_dev) if man_dev else None)
            device_id = pos or man_dev or f"dev{seq}"

            jv_dev = parse_jv_device(jv_text, filename=jv_file or "", roi_device=man_dev or pos)
            rec = build_record(src, ds_idx, device_id, roi_file, jv_file,
                               roi_arr, jv_dev, geometry=pr.get("geometry"))
            samples.append(rec)

            pairs.append({
                "ds_idx": ds_idx, "upload_id": uid, "bucket_dir": bucket_dir,
                "source": src, "roi_file": roi_file, "jv_file": jv_file,
                "mask_file": mask_file, "jv_path": jv_path, "jv_text": jv_text,
                "metrics": metrics6(rec), "pos": pos, "raw": raw_pair, "rec": rec,
            })

    if progress:
        progress(n, n, "done")
    diag.append(f"=> built {len(samples)} record(s) from {len(datasets)} dataset(s)")
    return {"datasets": datasets, "samples": samples,
            "mother_store": mother_store, "pairs": pairs}


# =========================================================================== #
#  §8  After build: labeling profiles + existing labels
# =========================================================================== #
def load_labeling(url: str, token: str, result: Dict[str, Any],
                  diag: Optional[list] = None) -> Dict[str, Any]:
    """Union manifest profiles + ML-lbl-prf*.json files; collect existing labels.

    Returns ``{profiles, labels, message}`` where *labels* is keyed by
    ``(ds_idx, jv_file)`` and *message* acknowledges what was found.
    """
    diag = diag if diag is not None else []
    datasets = result.get("datasets", [])

    # profiles embedded in manifests
    profiles: List[dict] = []
    seen_names = set()
    for ds in datasets:
        for p in nomad_manifest.profiles_in_manifest(ds.get("manifest", {})):
            name = p.get("name")
            if name and name not in seen_names:
                seen_names.add(name)
                profiles.append(p)

    # profiles stored as ML-lbl-prf*.json across the same uploads
    upload_ids = {ds["upload_id"] for ds in datasets if ds.get("upload_id")}
    try:
        for found in nomad_manifest.discover_profiles_in_uploads(url, token, upload_ids):
            p = found.get("profile", {})
            name = p.get("name") or found.get("name")
            if name and name not in seen_names:
                seen_names.add(name)
                profiles.append(p)
    except Exception as e:
        diag.append(f"profile discovery failed: {e}")

    # existing labels per pair
    labels: Dict[Tuple[int, str], dict] = {}
    for ds in datasets:
        ds_idx = datasets.index(ds)
        for jv_file, lab in nomad_manifest.existing_labels_in_manifest(
                ds.get("manifest", {})).items():
            labels[(ds_idx, jv_file)] = lab

    if labels:
        names = ", ".join(sorted(seen_names)) or "(unnamed)"
        msg = (f"Data already carries {len(labels)} label(s); "
               f"profile(s): {names}.")
    else:
        msg = "No existing labels found in the loaded data."
    diag.append(msg)
    return {"profiles": profiles, "labels": labels, "message": msg}


# =========================================================================== #
#  Convenience: full Section-1 load in one call
# =========================================================================== #
def load_dataset(url: str = URL_API, token: Optional[str] = None,
                 name_contains: str = "HZB_ML",
                 progress: Optional[Callable[[int, int, str], None]] = None
                 ) -> Dict[str, Any]:
    """Discovery sweep -> build -> labeling, in one call.

    Returns ``{datasets, samples, mother_store, pairs, profiles, labels,
    diag, message}``.
    """
    token = token or current_token()
    diag: List[str] = []
    descs = nomad_manifest.find_all_ml_manifests(url, token,
                                                 name_contains=name_contains, diag=diag)
    result = build(url, token, descs, device_pos, GRID_POSITIONS,
                   progress=progress, diag=diag)
    lbl = load_labeling(url, token, result, diag=diag)
    result.update(lbl)
    result["diag"] = diag
    return result


__all__ = [
    "current_token", "auth_status", "device_pos", "GRID_POSITIONS",
    "parse_jv_device", "decode_roi", "build_record", "metrics6",
    "build", "load_labeling", "load_dataset",
]
