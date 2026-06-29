# PL Image Feature Extractor

A Voilà / Jupyter web app for **NOMAD NORTH** that turns grayscale
photoluminescence (PL) images into a structured set of defect and texture
features, ready for machine-learning pipelines.

It loads every PL image from the ML buckets stored in a NOMAD upload, runs a
classical computer-vision engine on each image, lets you browse the detections
to verify quality, and writes the features back into each bucket as JSON + CSV —
registering the file in the bucket's manifest so it can be found later.

This is an **image-only** tool: it does not read or produce JV (current–voltage)
data. The CV is classical (no deep learning), deterministic, and reproducible,
and needs no per-image tuning.

---

## What it does

1. **Authenticate** — uses the personal access token NORTH injects into the
   kernel. Nothing to paste.
2. **Discover buckets** — scans one known upload (`ml_workflow_assets`) and finds
   every `ML_bucket*` folder containing an `ML-manifest*.json`.
3. **Load PL images** — downloads and decodes every ROI image (TIFF/PNG) in each
   bucket.
4. **Extract features** — runs the engine on each image: segments defects and
   computes global texture descriptors.
5. **Browse & verify** — an interactive slider steps through every image showing
   the original, the defect mask, the connected components, and a 3×3 defect
   heatmap, plus per-image metadata.
6. **Persist** — writes one `ML-features_<timestamp>.json` and `.csv` per bucket
   and registers them in that bucket's manifest.

---

## Repository layout

| File | Role |
|------|------|
| `feature_extraction_app.ipynb` | The Voilà app (UI, slider, buttons). Thin — all logic lives in the modules below. |
| `feature_loader.py` | Image-only core: discovery, image loading, extraction, feature-file building, manifest registration, persistence, slider rendering. |
| `pl_defect_engine.py` | The classical-CV engine: `DefectSegmenter`, `GridAnalyzer`, `FeatureExtractor`, `Visualizer`, and `analyze_image` / `analyze_full`. |

It also depends on the existing lab toolkit (must sit beside the app):
`api_calls.py`, `utils.py`, `nomad_data.py`, `nomad_manifest.py`, `bootstrap.py`,
`helmholtz_theme.py`, and `ml_labeling` (a permissive in-memory shim is used
automatically only if the real module is not importable, so your real one is
never shadowed).

---

## Requirements

The app installs anything missing on first run via `bootstrap.ensure_requirements`.
Direct dependencies:

```
numpy  opencv-python(-headless)  scikit-image  scipy  PyWavelets
matplotlib  Pillow  tifffile  ipywidgets  ipyevents  voila  requests
```

`ipyevents` powers keyboard navigation. If it is unavailable the arrow buttons
still work — only the keyboard shortcuts are disabled.

---

## Running

On NOMAD NORTH (token is provided by the environment):

```bash
voila feature_extraction_app.ipynb
```

Keep `feature_loader.py`, `pl_defect_engine.py`, and the lab toolkit modules in
the same folder as the notebook.

### Using the app

1. **Load images** — discovers buckets, downloads images, and extracts features.
   A run log and a per-bucket progress bar show what is happening.
2. **Browse** — use the on-screen ◀ / ▶ buttons, or click the image once and use
   the **← / →** keys and **Space** (next). The slider loops at either end.
   Under each image you see the ROI name, batch / bucket, device id, detector
   name, and summary stats (defect count, active blocks, defect area %, mean
   circularity).
3. **Write features to bucket(s)** — writes the JSON + CSV into each bucket and
   updates each manifest. This is a live write to NOMAD.

---

## Configuration: where the buckets live

By default the app reads buckets from a single upload:

```python
ASSETS_UPLOAD_ID   = "y1zbbHdUS5uRNzxRmTx1uw"   # the ml_workflow_assets upload
ASSETS_UPLOAD_NAME = "ml_workflow_assets"
```

Both are defined at the top of `feature_loader.py`. The discovery rule is
unchanged from the original batch sweep — a manifest qualifies only if its name
matches the manifest pattern **and** it lives inside an `ML_bucket*` folder — it
is simply scoped to this one upload.

To point elsewhere without editing the file, pass the upload through:

```python
import feature_loader as F
loaded = F.load_images(upload_id="<other_upload_id>", source_label="<label>")
```

All buckets in the upload share the `source_label`; each bucket is still
distinguished by its `bucket_dir` (shown in the UI and used to place its feature
files), so nothing collides.

---

## Output: what gets written

For each bucket, two files are written **into the bucket folder**:

### `ML-features_<timestamp>.json` — full nested map per image

```jsonc
{
  "format": "roi-feature-map",
  "version": 1,
  "engine": "pl_defect_engine",
  "engine_version": "1.0",
  "detector": "CLAHE -> bilateral -> Otsu/sigma-hybrid -> morphology -> CC",
  "created": "2026-06-23T12:00:00+00:00",
  "batch": "ml_workflow_assets",
  "bucket_dir": "ML_bucket_A",
  "n_images": 12,
  "images": [
    {
      "image_id": "ROI_1-a.tif",
      "roi_name": "ROI_1-a.tif",
      "device_id": "1-a",
      "grid_3x3": { "1": {"defect_pct": 4.2, "flag": 0}, "...": {} },
      "grid_density": { "1": 3.1, "...": 0 },
      "n_active_blocks": 2,
      "defects": [
        {"area_px": 318, "area_pct": 0.7, "bbox": [x,y,w,h],
         "centroid": [cx,cy], "circularity": 0.81, "polarity": "dark"}
      ],
      "summary": {"count": 6, "total_area_pct": 7.5,
                  "mean_circularity": 0.45, "std_circularity": 0.19,
                  "n_dark": 4, "n_bright": 2},
      "global_features": {
        "glcm": {"contrast": .., "correlation": .., "energy": .., "homogeneity": ..},
        "lbp_hist": [..10 bins..],
        "wavelet_energy": {"LL": .., "LH": .., "HL": .., "HH": ..},
        "hough_line_density": .., "distance_thickness": {"mean": .., "max": ..},
        "entropy": .., "skewness": .., "kurtosis": ..,
        "gradient_mean": .., "gradient_std": ..,
        "anisotropy_score": .., "fractal_dimension": ..
      }
    }
  ]
}
```

### `ML-features_<timestamp>.csv` — flat, ML-ready (one row per image)

Columns: `roi_name`, `device_id`, then the flattened feature keys:

```
def_count, def_total_area_pct, def_mean_circularity, def_std_circularity,
def_n_dark, def_n_bright, def_n_active_blocks,
grid_pct_1..9, grid_flag_1..9,
glcm_contrast, glcm_correlation, glcm_energy, glcm_homogeneity,
lbp_0..lbp_9,
wav_LL, wav_LH, wav_HL, wav_HH,
tex_thickness_mean, tex_thickness_max, tex_hough_line_density,
tex_entropy, tex_skewness, tex_kurtosis,
tex_gradient_mean, tex_gradient_std, tex_anisotropy_score, tex_fractal_dimension
```

Namespace prefixes (`def_`, `grid_`, `glcm_`, `lbp_`, `wav_`, `tex_`) keep the
columns unambiguous and collision-free.

### Manifest registration

The bucket's existing manifest is updated **in place** so the feature file is
findable two ways:

- A top-level `feature_extraction` block:

  ```jsonc
  "feature_extraction": {
    "engine": "pl_defect_engine", "engine_version": "1.0",
    "detector": "...", "created": "...",
    "features_json": "ML-features_<ts>.json",
    "features_csv":  "ML-features_<ts>.csv",
    "n_images": 12,
    "index": { "ROI_1-a.tif": {"file": "ML-features_<ts>.json", "key": "ROI_1-a.tif"} }
  }
  ```

- A per-pair pointer on each ROI in the `roi-jv-bucket` layout:

  ```jsonc
  "features_ref": {"file": "ML-features_<ts>.json", "key": "ROI_1-a.tif"}
  ```

---

## The feature set

**Segmentation** (`DefectSegmenter`): CLAHE contrast normalization → bilateral
denoise → hybrid Otsu / robust-σ threshold → morphological open+close →
connected-component labeling. Both dark defects and bright artefacts are
detected and separated by local-background polarity.

**Per defect:** area (px and % of image), bounding box, centroid, circularity,
polarity (`dark` / `bright`).

**Spatial:** a 3×3 grid with per-block defect % and an "active" flag
(≥ 15 % defect pixels), plus a neighbour-smoothed density map.

**Global texture:** GLCM (contrast / correlation / energy / homogeneity), uniform
LBP histogram, wavelet sub-band energy (LL/LH/HL/HH), Hough scratch-line density,
distance-transform thickness (mean/max), image entropy, intensity skewness and
kurtosis, gradient mean/std, gradient anisotropy, and fractal dimension.

---

## Programmatic use (headless)

Everything the UI does is available as plain functions:

```python
import feature_loader as F

# 1. discover + load + extract (defaults to the ml_workflow_assets upload)
loaded = F.load_images(token=F.current_token())
print(len(loaded["images"]), "images from", len(loaded["datasets"]), "buckets")

# 2. inspect one image's features
rec = loaded["images"][0]
print(rec["feature_map"]["summary"])
print(rec["flat"]["tex_entropy"])

# 3. write features back to every bucket + register in manifests
summaries = F.persist_all(F.URL_API, F.current_token(), loaded)
for s in summaries:
    print(s["source"], "->", s["features_json"])
```

Key functions:

- `discover_buckets(url, token, upload_id=ASSETS_UPLOAD_ID, source_label=ASSETS_UPLOAD_NAME)` → list of bucket descriptors.
- `load_and_extract(url, token, descs)` → `{datasets, images, by_bucket}`.
- `build_feature_files(bucket_desc, image_recs)` → `(json_name, json_bytes, csv_name, csv_bytes, registry)`.
- `register_in_manifest(manifest, registry, image_recs)` → updated manifest.
- `persist_bucket(...)` / `persist_all(...)` → write files + push manifest.
- `render_panel_png(rec)` / `image_info(rec)` → slider preview + facts.

Each image record carries: `roi_name`, `roi_file`, `roi_path`, `device_id`,
`geometry`, `source`, `batch`, `bucket_dir`, `upload_id`, `engine`, `detector`,
the nested `feature_map`, the flat `flat` dict, `readable`, and (for the slider)
the decoded `arr` plus cached `_gray` / `_mask` / `_labels` / `_grid`.

---

## Reproducibility & robustness

- **Deterministic:** no randomness anywhere; the same image always yields the
  same features (the engine seeds scikit-image's Hough transform, which is
  otherwise random). Engine objects are reused as singletons across images.
- **Graceful degradation:** a missing or unreadable image does not abort the
  run — its features become empty/NaN, its slider panel shows a placeholder, and
  the rest of the bucket still processes. Network and per-file errors are logged
  to the run log and skipped.
- **No per-image tuning:** thresholds adapt via CLAHE + local-background
  statistics, so the same settings work across images and datasets.

---

## Extending / swapping the engine

The engine exposes a single hook, `extract_image_features(roi_arr, ...)`, that
returns a flat dict of scalar features. To use a different feature extractor,
replace that function (or `analyze_image` / `analyze_full`) in
`pl_defect_engine.py`. As long as it returns JSON-serializable scalars, the new
features flow automatically into the JSON, the CSV, and the manifest registry —
no change needed in `feature_loader.py` or the notebook.

---

## Troubleshooting

- **"no NORTH session token found"** — the app could not read
  `NOMAD_CLIENT_ACCESS_TOKEN`. Run it inside NORTH; the token is injected there.
- **0 buckets found** — check the run log. The discovery only matches
  `ML_bucket*` folders containing an `ML-manifest*.json` inside the configured
  upload. Confirm `ASSETS_UPLOAD_ID` points at the right upload.
- **Keyboard arrows do nothing** — click the image once to give it focus; if it
  still does nothing, `ipyevents` may be missing (the ◀ / ▶ buttons always work).
- **Write fails** — confirm you have write access to the upload and that NOMAD is
  reachable; errors appear under the "Persist features" panel.

---

## Theme

The UI follows the Helmholtz corporate look (primary blue `#005AA0`) via
`helmholtz_theme.py`. The official Helmholtz logo is intentionally not embedded;
only the colour palette and simple accents are used.
