"""
section1_integration.py
=======================

Drop-in wiring of the PL defect engine into the NOMAD Section-1 loader (Doc 1).

The engine exposes exactly the §7 contract:

    extract_image_features(roi_arr, *, device_id, roi_name, geometry, jv_dev) -> flat dict
    make_thumbnail_b64(roi_arr) -> base64 png str

so the only change inside Section 1 is the two lines shown in §7.  Below is a
stub ``build_record`` illustrating precisely where they go; copy these two lines
into the real ``build_record`` (after ``roi_arr`` has been decoded) and delete
the built-in texture-feature block.
"""

from pl_defect_engine import extract_image_features, make_thumbnail_b64


def build_record(source, ds_idx, device_id, roi_name, jv_name,
                 roi_arr, jv_dev):
    """Illustrative — mirrors Doc 1 §6 record assembly, focusing on the hook."""
    rec = {
        # --- identity (Doc 1 §6) -----------------------------------------
        "batch": source, "mother_id": source, "mother": source,
        "ds_idx": ds_idx, "device_id": device_id,
        "roi_name": roi_name, "jv_name": jv_name,
    }

    # --- JV metrics + curves come from jv_dev (parse_jv_device) ----------
    rec.update(jv_dev or {})

    # >>> SECTION-1 §7 HOOK — the two lines you copy in <<<<<<<<<<<<<<<<<<<<
    feats = extract_image_features(
        roi_arr,
        device_id=device_id,
        roi_name=roi_name,
        geometry=(jv_dev or {}).get("geometry"),
        jv_dev=jv_dev,
    )
    rec.update(feats)                                    # merge image features
    rec["roi_thumb"] = make_thumbnail_b64(roi_arr)       # hover/export preview
    # >>> end hook >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    return rec


# Self-check: the hook honours the contract even with no image present.
if __name__ == "__main__":
    import numpy as np

    # 1) normal ROI
    roi = (np.random.default_rng(0).normal(140, 25, (180, 220))).astype(np.float32)
    rec = build_record("HZB_ML_demo", 0, "1-a", "ROI_1-a.tif", "JV_1-a.txt",
                       roi, jv_dev={"PCE_rev": 21.0, "Voc_rev": 1.03})
    img_keys = [k for k in rec if k.startswith(("roi_", "def_", "grid_",
                "glcm_", "lbp_", "wav_", "tex_"))]
    print(f"record keys: {len(rec)}  (image-feature keys: {len(img_keys)})")
    print("viewer keys present:",
          all(k in rec for k in ("roi_mean", "roi_max", "roi_std",
                                 "roi_CV", "roi_SNR", "roi_gradient", "roi_thumb")))
    print("JV keys preserved:", rec["PCE_rev"], rec["Voc_rev"])

    # 2) missing ROI -> degrades to NaN, JV point still survives
    rec2 = build_record("HZB_ML_demo", 0, "1-b", "ROI_1-b.tif", "JV_1-b.txt",
                        None, jv_dev={"PCE_rev": 19.4})
    print("missing-ROI roi_mean is NaN:", rec2["roi_mean"] != rec2["roi_mean"],
          "| thumb empty:", rec2["roi_thumb"] == "",
          "| JV survives:", rec2["PCE_rev"])
