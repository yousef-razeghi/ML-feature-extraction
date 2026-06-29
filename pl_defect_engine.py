"""
pl_defect_engine.py
===================

Classical-CV defect detection + feature-extraction engine for grayscale
photoluminescence (PL) images.

Two ways to use it:

  1. Standalone analysis (Doc 2 contract): ``analyze_image(img, image_id)``
     returns the full nested feature map (grid_3x3, defects[], summary,
     global_features).

  2. Section-1 hook (Doc 1 §7): ``extract_image_features(roi_arr, ...)``
     returns a FLAT dict of scalar features whose keys do not collide with the
     JV metric keys, plus the viewer's required keys
     (roi_mean/roi_max/roi_std/roi_CV/roi_SNR/roi_gradient).  Pair it with
     ``make_thumbnail_b64`` for the hover preview.

Design rules honoured here:
  * Deterministic — no randomness anywhere; same image in => same dict out.
  * Robust — every optional dependency is soft; a missing lib degrades the
    relevant features to NaN instead of raising.
  * Tolerant of ``roi_arr is None`` (returns NaN-filled features, empty thumb).
  * No per-image tuning required; thresholds adapt via CLAHE + Otsu/adaptive.
  * Fast enough to run once per pair at load time.

Modular classes: DefectSegmenter, GridAnalyzer, FeatureExtractor, Visualizer.
"""

from __future__ import annotations

import base64
import io
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Soft / optional dependencies.  Each is wrapped so the engine still runs (with
# the corresponding feature group degraded to NaN) if the library is absent.
# ---------------------------------------------------------------------------
try:
    import cv2
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    _HAS_CV2 = False

try:
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    from skimage.measure import label as sk_label, regionprops, shannon_entropy
    from skimage.filters import threshold_otsu, sobel
    from skimage.transform import probabilistic_hough_line
    from skimage.feature import canny
    _HAS_SKIMAGE = True
except Exception:  # pragma: no cover
    _HAS_SKIMAGE = False

try:
    import pywt
    _HAS_PYWT = True
except Exception:  # pragma: no cover
    _HAS_PYWT = False

try:
    from scipy import ndimage as ndi
    from scipy.stats import skew as _skew, kurtosis as _kurt
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


NAN = float("nan")


# ===========================================================================
# Image normalisation helpers
# ===========================================================================
def to_gray_uint8(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Coerce an arbitrary ROI array to a single-channel uint8 image.

    Handles None, float images, 16-bit TIFFs, and H x W x C colour.  Uses a
    1-99 percentile contrast stretch so wildly different bit depths land on a
    comparable 0-255 scale (important for cross-dataset stability).
    """
    if arr is None:
        return None
    a = np.asarray(arr)
    if a.size == 0:
        return None
    # Collapse channels (PL is grayscale; a colour TIFF is luminance-averaged).
    if a.ndim == 3:
        if a.shape[2] == 4:        # drop alpha
            a = a[..., :3]
        if a.shape[2] == 3:
            a = a[..., :3].mean(axis=2)
        else:
            a = a.mean(axis=2)
    a = a.astype(np.float64)
    if not np.isfinite(a).any():
        return None
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(a, (1, 99))
    if hi <= lo:                  # flat image — fall back to full range
        lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros(a.shape, dtype=np.uint8)
    a = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    return (a * 255.0).round().astype(np.uint8)


def _safe(fn, default=NAN):
    """Run ``fn`` and swallow any error, returning ``default`` instead."""
    try:
        v = fn()
        return v if v is not None else default
    except Exception:
        return default


# ===========================================================================
# DefectSegmenter
# ===========================================================================
@dataclass
class Defect:
    area_px: int
    area_pct: float
    bbox: List[int]          # [x, y, w, h]
    centroid: List[float]    # [x, y]
    circularity: float
    polarity: str            # "dark" | "bright"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "area_px": int(self.area_px),
            "area_pct": float(self.area_pct),
            "bbox": [int(v) for v in self.bbox],
            "centroid": [float(self.centroid[0]), float(self.centroid[1])],
            "circularity": float(self.circularity),
            "polarity": self.polarity,
        }


class DefectSegmenter:
    """Robust hybrid segmentation: CLAHE -> denoise -> Otsu+adaptive ->
    morphology (open+close) -> connected components -> per-blob features.

    The segmenter detects BOTH dark and bright deviations from a smoothed local
    background, so dark blobs (true defects) and bright artefacts are both
    captured and then separated by polarity.
    """

    def __init__(
        self,
        clahe_clip: float = 2.0,
        clahe_grid: int = 8,
        morph_kernel: int = 3,
        min_area_frac: float = 1e-4,     # discard noise < 0.01% of image
        dev_sigma: float = 2.5,          # deviation threshold in robust sigmas
        bg_block_frac: float = 0.12,     # background estimate window ~12% of W
    ):
        self.clahe_clip = clahe_clip
        self.clahe_grid = max(1, int(clahe_grid))
        self.morph_kernel = max(1, int(morph_kernel))
        self.min_area_frac = min_area_frac
        self.dev_sigma = dev_sigma
        self.bg_block_frac = bg_block_frac

    # -- preprocessing ------------------------------------------------------
    def preprocess(self, gray: np.ndarray) -> np.ndarray:
        """CLAHE contrast normalisation + edge-preserving denoise."""
        if _HAS_CV2:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip,
                tileGridSize=(self.clahe_grid, self.clahe_grid),
            )
            eq = clahe.apply(gray)
            # Bilateral keeps blob/scratch edges crisp while killing noise.
            return cv2.bilateralFilter(eq, d=5, sigmaColor=40, sigmaSpace=5)
        # No OpenCV: fall back to a light Gaussian (scipy) or identity.
        if _HAS_SCIPY:
            return ndi.gaussian_filter(gray, sigma=1.0).astype(np.uint8)
        return gray

    # -- background / deviation map ----------------------------------------
    def _background(self, g: np.ndarray) -> np.ndarray:
        """Large-kernel blur => slowly-varying illumination estimate."""
        k = max(3, int(min(g.shape) * self.bg_block_frac) | 1)  # odd kernel
        if _HAS_CV2:
            return cv2.GaussianBlur(g.astype(np.float32), (k, k), 0)
        if _HAS_SCIPY:
            return ndi.gaussian_filter(g.astype(np.float32), sigma=k / 4.0)
        return np.full_like(g, float(g.mean()), dtype=np.float32)

    def segment(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (labels, mask, dev) where mask is the cleaned binary defect
        mask and dev is the background-subtracted deviation image (signed)."""
        proc = self.preprocess(gray)
        bg = self._background(proc)
        dev = proc.astype(np.float32) - bg            # +bright / -dark

        # Robust scale via MAD (illumination-invariant, outlier-resistant).
        med = float(np.median(dev))
        mad = float(np.median(np.abs(dev - med))) or 1.0
        sigma = 1.4826 * mad
        thr = self.dev_sigma * sigma

        dev_mask = np.abs(dev - med) > thr            # local-contrast defects

        # Hybrid global term: Otsu on the absolute deviation catches large,
        # low-contrast blobs the local sigma test may under-segment.
        otsu_mask = np.zeros_like(dev_mask)
        absdev = np.abs(dev - med)
        if _HAS_SKIMAGE and absdev.max() > absdev.min():
            t = _safe(lambda: threshold_otsu(absdev), default=thr)
            otsu_mask = absdev > max(t, 0.6 * thr)
        elif _HAS_CV2:
            ad = cv2.normalize(absdev, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            _, om = cv2.threshold(ad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            otsu_mask = om > 0

        mask = (dev_mask | otsu_mask).astype(np.uint8)

        # Morphology: open removes speckle, close fills blob interiors.
        mask = self._morph(mask)

        labels = self._label(mask)
        return labels, mask, dev

    def _morph(self, mask: np.ndarray) -> np.ndarray:
        k = self.morph_kernel
        if _HAS_CV2:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
            return m
        if _HAS_SCIPY:
            st = np.ones((k, k), bool)
            m = ndi.binary_opening(mask, st)
            m = ndi.binary_closing(m, st)
            return m.astype(np.uint8)
        return mask

    def _label(self, mask: np.ndarray) -> np.ndarray:
        if _HAS_SKIMAGE:
            return sk_label(mask, connectivity=2)
        if _HAS_SCIPY:
            lab, _ = ndi.label(mask)
            return lab
        if _HAS_CV2:
            _, lab = cv2.connectedComponents(mask.astype(np.uint8))
            return lab
        return mask.astype(np.int32)

    # -- per-blob extraction ------------------------------------------------
    def extract_defects(
        self, labels: np.ndarray, dev: np.ndarray
    ) -> List[Defect]:
        H, W = labels.shape
        img_area = float(H * W)
        min_area = max(4, int(self.min_area_frac * img_area))
        out: List[Defect] = []

        ids = [i for i in np.unique(labels) if i != 0]
        for i in ids:
            comp = labels == i
            area = int(comp.sum())
            if area < min_area:
                continue
            ys, xs = np.where(comp)
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            bbox = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]
            cx, cy = float(xs.mean()), float(ys.mean())
            perim = self._perimeter(comp)
            circ = (4.0 * math.pi * area / (perim * perim)) if perim > 0 else 0.0
            circ = float(min(circ, 1.0))     # discretisation can exceed 1
            polarity = "bright" if float(dev[comp].mean()) >= 0 else "dark"
            out.append(
                Defect(area, 100.0 * area / img_area, bbox, [cx, cy], circ, polarity)
            )
        # Deterministic ordering: largest first.
        out.sort(key=lambda d: (-d.area_px, d.bbox[0], d.bbox[1]))
        return out

    def _perimeter(self, comp: np.ndarray) -> float:
        if _HAS_CV2:
            m = comp.astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                return float(sum(cv2.arcLength(c, True) for c in cnts))
        # Fallback: count boundary pixels.
        if _HAS_SCIPY:
            er = ndi.binary_erosion(comp)
            return float((comp & ~er).sum())
        return float(comp.sum()) ** 0.5 * 4.0


# ===========================================================================
# GridAnalyzer
# ===========================================================================
class GridAnalyzer:
    """3x3 spatial defect map + neighbour-smoothed density."""

    def __init__(self, active_thresh_pct: float = 15.0):
        self.active_thresh_pct = active_thresh_pct

    def analyze(self, mask: np.ndarray) -> Tuple[Dict[str, dict], int, Dict[str, float]]:
        H, W = mask.shape
        ys = np.linspace(0, H, 4, dtype=int)
        xs = np.linspace(0, W, 4, dtype=int)
        grid: Dict[str, dict] = {}
        pct = np.zeros((3, 3))
        for r in range(3):
            for c in range(3):
                block = mask[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                p = 100.0 * float(block.mean()) if block.size else 0.0
                pct[r, c] = p
                key = str(r * 3 + c + 1)
                grid[key] = {
                    "defect_pct": round(p, 4),
                    "flag": int(p >= self.active_thresh_pct),
                }
        active = int(sum(b["flag"] for b in grid.values()))

        # Neighbour influence: 3x3 box-mean over the block grid (optional smooth).
        dens: Dict[str, float] = {}
        for r in range(3):
            for c in range(3):
                sub = pct[max(0, r - 1):r + 2, max(0, c - 1):c + 2]
                dens[str(r * 3 + c + 1)] = round(float(sub.mean()), 4)
        return grid, active, dens


# ===========================================================================
# FeatureExtractor (global texture / structure features)
# ===========================================================================
class FeatureExtractor:
    """GLCM, LBP, wavelet, Hough scratch density, distance-transform thickness,
    entropy, skew/kurtosis, gradient stats, anisotropy, fractal dimension."""

    def __init__(self, lbp_points: int = 8, lbp_radius: int = 1):
        self.lbp_points = lbp_points
        self.lbp_radius = lbp_radius

    # -- GLCM ---------------------------------------------------------------
    def glcm(self, gray: np.ndarray) -> Dict[str, float]:
        if not _HAS_SKIMAGE:
            return {k: NAN for k in ("contrast", "correlation", "energy", "homogeneity")}

        def _c():
            q = (gray.astype(np.uint16) // 4).astype(np.uint8)   # 64 levels
            g = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2,
                             3 * np.pi / 4], levels=64, symmetric=True, normed=True)
            return {
                "contrast": float(graycoprops(g, "contrast").mean()),
                "correlation": float(graycoprops(g, "correlation").mean()),
                "energy": float(graycoprops(g, "energy").mean()),
                "homogeneity": float(graycoprops(g, "homogeneity").mean()),
            }

        return _safe(_c, default={k: NAN for k in
                     ("contrast", "correlation", "energy", "homogeneity")})

    # -- LBP ----------------------------------------------------------------
    def lbp_hist(self, gray: np.ndarray) -> List[float]:
        if not _HAS_SKIMAGE:
            return [NAN] * (self.lbp_points + 2)

        def _c():
            P = self.lbp_points
            lbp = local_binary_pattern(gray, P, self.lbp_radius, method="uniform")
            nbins = P + 2
            h, _ = np.histogram(lbp, bins=nbins, range=(0, nbins), density=True)
            return [float(x) for x in h]

        return _safe(_c, default=[NAN] * (self.lbp_points + 2))

    # -- Wavelet ------------------------------------------------------------
    def wavelet_energy(self, gray: np.ndarray) -> Dict[str, float]:
        keys = ("LL", "LH", "HL", "HH")
        if not _HAS_PYWT:
            return {k: NAN for k in keys}

        def _c():
            cA, (cH, cV, cD) = pywt.dwt2(gray.astype(np.float32), "db2")
            e = lambda x: float(np.sum(x.astype(np.float64) ** 2) / x.size)
            return {"LL": e(cA), "LH": e(cH), "HL": e(cV), "HH": e(cD)}

        return _safe(_c, default={k: NAN for k in keys})

    # -- Hough scratch density ---------------------------------------------
    def hough_line_density(self, gray: np.ndarray) -> float:
        def _c():
            H, W = gray.shape
            diag = math.hypot(H, W)
            if _HAS_SKIMAGE:
                edges = canny(gray.astype(np.float32) / 255.0, sigma=2.0)
                try:
                    lines = probabilistic_hough_line(
                        edges, threshold=10, line_length=int(0.15 * diag),
                        line_gap=5, rng=0)           # newer skimage
                except TypeError:
                    try:
                        lines = probabilistic_hough_line(
                            edges, threshold=10, line_length=int(0.15 * diag),
                            line_gap=5, seed=0)      # older skimage
                    except TypeError:
                        lines = probabilistic_hough_line(
                            edges, threshold=10, line_length=int(0.15 * diag),
                            line_gap=5)              # no seed param at all
                total = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in lines)
                return float(total / (diag * 4.0))      # normalised score
            if _HAS_CV2:
                edges = cv2.Canny(gray, 50, 150)
                lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40,
                                        minLineLength=int(0.15 * diag), maxLineGap=5)
                if lines is None:
                    return 0.0
                total = sum(math.hypot(x2 - x1, y2 - y1)
                            for x1, y1, x2, y2 in lines[:, 0])
                return float(total / (diag * 4.0))
            return NAN

        return _safe(_c)

    # -- Distance-transform thickness (on defect mask) ----------------------
    def thickness(self, mask: np.ndarray) -> Tuple[float, float]:
        def _c():
            if mask.sum() == 0:
                return (0.0, 0.0)
            if _HAS_CV2:
                dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            elif _HAS_SCIPY:
                dt = ndi.distance_transform_edt(mask)
            else:
                return (NAN, NAN)
            vals = dt[mask > 0]
            # thickness ~ 2x the distance-to-edge.
            return (float(2.0 * vals.mean()), float(2.0 * vals.max()))

        return _safe(_c, default=(NAN, NAN))

    # -- Intensity-statistics + gradients + anisotropy ----------------------
    def intensity_stats(self, gray: np.ndarray) -> Dict[str, float]:
        g = gray.astype(np.float64).ravel()
        out: Dict[str, float] = {}
        out["entropy"] = _safe(
            lambda: float(shannon_entropy(gray)) if _HAS_SKIMAGE else self._entropy(gray))
        if _HAS_SCIPY:
            out["skewness"] = _safe(lambda: float(_skew(g)))
            out["kurtosis"] = _safe(lambda: float(_kurt(g)))
        else:
            out["skewness"] = _safe(lambda: self._skew(g))
            out["kurtosis"] = _safe(lambda: self._kurt(g))
        gm, gs, aniso = self._gradients(gray)
        out["gradient_mean"] = gm
        out["gradient_std"] = gs
        out["anisotropy_score"] = aniso
        out["fractal_dimension"] = _safe(lambda: self._fractal(gray))
        return out

    def _gradients(self, gray: np.ndarray) -> Tuple[float, float, float]:
        def _c():
            if _HAS_CV2:
                gx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
                gy = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
            elif _HAS_SCIPY:
                gx = ndi.sobel(gray.astype(float), axis=1)
                gy = ndi.sobel(gray.astype(float), axis=0)
            else:
                gy, gx = np.gradient(gray.astype(float))
            mag = np.hypot(gx, gy)
            # Anisotropy via structure-tensor eigenvalue ratio: ~1 => scratchy
            # (directional), ~0 => isotropic (blobby texture).
            Jxx, Jyy, Jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
            tr = Jxx + Jyy
            det = Jxx * Jyy - Jxy * Jxy
            disc = max(tr * tr - 4 * det, 0.0) ** 0.5
            l1, l2 = (tr + disc) / 2.0, (tr - disc) / 2.0
            aniso = float((l1 - l2) / (l1 + l2)) if (l1 + l2) > 0 else 0.0
            return float(mag.mean()), float(mag.std()), aniso

        return _safe(_c, default=(NAN, NAN, NAN))

    # -- pure-numpy fallbacks ----------------------------------------------
    @staticmethod
    def _entropy(gray: np.ndarray) -> float:
        h, _ = np.histogram(gray, bins=256, range=(0, 256), density=True)
        h = h[h > 0]
        return float(-(h * np.log2(h)).sum())

    @staticmethod
    def _skew(g: np.ndarray) -> float:
        m, s = g.mean(), g.std()
        return float(((g - m) ** 3).mean() / (s ** 3)) if s > 0 else 0.0

    @staticmethod
    def _kurt(g: np.ndarray) -> float:
        m, s = g.mean(), g.std()
        return float(((g - m) ** 4).mean() / (s ** 4) - 3.0) if s > 0 else 0.0

    @staticmethod
    def _fractal(gray: np.ndarray) -> float:
        """Minkowski-Bouligand (box-counting) dimension on a Canny/edge map."""
        if _HAS_CV2:
            edges = cv2.Canny(gray, 50, 150) > 0
        elif _HAS_SKIMAGE:
            edges = canny(gray.astype(np.float32) / 255.0, sigma=1.5)
        else:
            gy, gx = np.gradient(gray.astype(float))
            mag = np.hypot(gx, gy)
            edges = mag > (mag.mean() + mag.std())
        Z = edges
        if Z.sum() == 0:
            return 0.0
        p = min(Z.shape)
        n = 2 ** int(np.floor(np.log2(p)))
        if n < 2:
            return 0.0
        sizes = 2 ** np.arange(int(np.log2(n)), 1, -1)
        counts = []
        for size in sizes:
            S = np.add.reduceat(
                np.add.reduceat(Z, np.arange(0, Z.shape[0], size), axis=0),
                np.arange(0, Z.shape[1], size), axis=1)
            counts.append(np.count_nonzero(S))
        counts = np.array(counts, dtype=float)
        sizes = np.array(sizes, dtype=float)
        if len(sizes) < 2 or np.any(counts == 0):
            ok = counts > 0
            counts, sizes = counts[ok], sizes[ok]
            if len(sizes) < 2:
                return 0.0
        coeffs = np.polyfit(np.log(sizes), np.log(counts), 1)
        return float(-coeffs[0])


# ===========================================================================
# Visualizer (matplotlib overlays; used by the Voila app)
# ===========================================================================
class Visualizer:
    """Builds the four matplotlib panels.  Imported lazily so the engine has no
    hard matplotlib dependency when used purely as a feature hook."""

    @staticmethod
    def panels(gray, mask, labels, grid, fig=None):
        import matplotlib.pyplot as plt
        from matplotlib import cm
        if fig is None:
            fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        else:
            axes = fig.subplots(1, 4)

        axes[0].imshow(gray, cmap="gray"); axes[0].set_title("Original")

        ov = np.dstack([gray] * 3).astype(np.float32) / 255.0
        ov[mask > 0] = [1.0, 0.15, 0.15]
        axes[1].imshow(ov); axes[1].set_title("Defect mask overlay")

        # Coloured connected components.
        ncc = int(labels.max())
        disp = np.zeros((*labels.shape, 3))
        if ncc:
            colours = cm.get_cmap("tab20", ncc)
            for i in range(1, ncc + 1):
                disp[labels == i] = colours(i - 1)[:3]
        axes[2].imshow(disp); axes[2].set_title(f"Components (n={ncc})")

        # 3x3 grid heatmap.
        H, W = gray.shape
        heat = np.zeros((3, 3))
        for r in range(3):
            for c in range(3):
                heat[r, c] = grid[str(r * 3 + c + 1)]["defect_pct"]
        axes[3].imshow(gray, cmap="gray")
        axes[3].imshow(np.kron(heat, np.ones((H // 3, W // 3))),
                       cmap="hot", alpha=0.45, extent=(0, W, H, 0))
        axes[3].set_title("3x3 grid heatmap")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        return fig


# ===========================================================================
# Top-level analysis (Doc 2 structured contract)
# ===========================================================================
def analyze_image(
    img: Optional[np.ndarray],
    image_id: str = "image",
    *,
    segmenter: Optional[DefectSegmenter] = None,
    grid: Optional[GridAnalyzer] = None,
    extractor: Optional[FeatureExtractor] = None,
) -> Dict[str, Any]:
    """Full nested feature map for one image (grid_3x3 / defects / summary /
    global_features).  Never raises on bad input — returns a valid skeleton
    with NaNs instead."""
    fm, *_ = analyze_full(img, image_id, segmenter=segmenter, grid=grid,
                          extractor=extractor)
    return fm


def analyze_full(
    img: Optional[np.ndarray],
    image_id: str = "image",
    *,
    segmenter: Optional[DefectSegmenter] = None,
    grid: Optional[GridAnalyzer] = None,
    extractor: Optional[FeatureExtractor] = None,
):
    """Like :func:`analyze_image` but also returns the intermediate arrays the
    slider needs for overlays: ``(feature_map, gray, mask, labels, grid_map)``.
    On unreadable input returns ``(empty_map, None, None, None, {})``.
    """
    seg = segmenter or DefectSegmenter()
    gan = grid or GridAnalyzer()
    fex = extractor or FeatureExtractor()

    gray = to_gray_uint8(img)
    if gray is None or gray.ndim != 2 or min(gray.shape) < 4:
        return _empty_feature_map(image_id, fex), None, None, None, {}

    labels, mask, dev = seg.segment(gray)
    defects = seg.extract_defects(labels, dev)
    grid_map, n_active, density = gan.analyze(mask)

    H, W = gray.shape
    img_area = float(H * W)
    total_area_pct = 100.0 * float(mask.sum()) / img_area
    circs = [d.circularity for d in defects]
    mean_thick, max_thick = fex.thickness(mask)

    gfeat = {
        "glcm": fex.glcm(gray),
        "lbp_hist": fex.lbp_hist(gray),
        "wavelet_energy": fex.wavelet_energy(gray),
        "hough_line_density": fex.hough_line_density(gray),
        "distance_thickness": {"mean": mean_thick, "max": max_thick},
        **fex.intensity_stats(gray),
    }

    fm = {
        "image_id": image_id,
        "grid_3x3": grid_map,
        "grid_density": density,
        "n_active_blocks": n_active,
        "defects": [d.as_dict() for d in defects],
        "summary": {
            "count": len(defects),
            "total_area_pct": round(total_area_pct, 4),
            "mean_circularity": round(float(np.mean(circs)), 4) if circs else 0.0,
            "std_circularity": round(float(np.std(circs)), 4) if circs else 0.0,
            "n_dark": int(sum(d.polarity == "dark" for d in defects)),
            "n_bright": int(sum(d.polarity == "bright" for d in defects)),
        },
        "global_features": gfeat,
    }
    return fm, gray, mask, labels, grid_map


def _empty_feature_map(image_id: str, fex: FeatureExtractor) -> Dict[str, Any]:
    return {
        "image_id": image_id,
        "grid_3x3": {str(i): {"defect_pct": NAN, "flag": 0} for i in range(1, 10)},
        "grid_density": {str(i): NAN for i in range(1, 10)},
        "n_active_blocks": 0,
        "defects": [],
        "summary": {"count": 0, "total_area_pct": NAN, "mean_circularity": NAN,
                    "std_circularity": NAN, "n_dark": 0, "n_bright": 0},
        "global_features": {
            "glcm": {k: NAN for k in ("contrast", "correlation", "energy", "homogeneity")},
            "lbp_hist": [NAN] * (fex.lbp_points + 2),
            "wavelet_energy": {k: NAN for k in ("LL", "LH", "HL", "HH")},
            "hough_line_density": NAN,
            "distance_thickness": {"mean": NAN, "max": NAN},
            "entropy": NAN, "skewness": NAN, "kurtosis": NAN,
            "gradient_mean": NAN, "gradient_std": NAN,
            "anisotropy_score": NAN, "fractal_dimension": NAN,
        },
    }


# ===========================================================================
# Flattening (for CSV export AND the Section-1 flat hook)
# ===========================================================================
def flatten_feature_map(fm: Dict[str, Any]) -> Dict[str, float]:
    """Flatten the nested map into scalar columns with stable, namespaced keys.

    Prefixes (def_/grid_/glcm_/lbp_/wav_/tex_) guarantee NO collision with the
    JV metric keys from Doc 1 §6 (Jsc_*, Voc_*, FF_*, PCE_*, ... hysteresis...).
    """
    out: Dict[str, float] = {}
    s = fm.get("summary", {})
    out["def_count"] = s.get("count", NAN)
    out["def_total_area_pct"] = s.get("total_area_pct", NAN)
    out["def_mean_circularity"] = s.get("mean_circularity", NAN)
    out["def_std_circularity"] = s.get("std_circularity", NAN)
    out["def_n_dark"] = s.get("n_dark", NAN)
    out["def_n_bright"] = s.get("n_bright", NAN)
    out["def_n_active_blocks"] = fm.get("n_active_blocks", NAN)

    for k, v in fm.get("grid_3x3", {}).items():
        out[f"grid_pct_{k}"] = v.get("defect_pct", NAN)
        out[f"grid_flag_{k}"] = v.get("flag", NAN)

    g = fm.get("global_features", {})
    for k, v in g.get("glcm", {}).items():
        out[f"glcm_{k}"] = v
    for i, v in enumerate(g.get("lbp_hist", [])):
        out[f"lbp_{i}"] = v
    for k, v in g.get("wavelet_energy", {}).items():
        out[f"wav_{k}"] = v
    dt = g.get("distance_thickness", {})
    out["tex_thickness_mean"] = dt.get("mean", NAN)
    out["tex_thickness_max"] = dt.get("max", NAN)
    for k in ("hough_line_density", "entropy", "skewness", "kurtosis",
              "gradient_mean", "gradient_std", "anisotropy_score",
              "fractal_dimension"):
        out[f"tex_{k}"] = g.get(k, NAN)
    return out


# ===========================================================================
# Thumbnail (kept identical-in-spirit to the app's make_thumbnail_b64)
# ===========================================================================
def make_thumbnail_b64(roi_arr: Optional[np.ndarray], size: int = 96) -> str:
    """1-99 percentile contrast stretch -> small PNG -> base64 string.
    Returns '' if the array is missing/unreadable."""
    gray = to_gray_uint8(roi_arr)
    if gray is None:
        return ""
    try:
        from PIL import Image
        im = Image.fromarray(gray)
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        # PIL absent: encode raw PNG via matplotlib as a last resort.
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            buf = io.BytesIO()
            plt.imsave(buf, gray, cmap="gray", format="png")
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return ""


# ===========================================================================
# >>> SECTION-1 HOOK (Doc 1 §7) <<<
# ===========================================================================
# Shared singletons so per-pair calls don't rebuild the CLAHE/skimage objects.
_DEFAULT_SEG = DefectSegmenter()
_DEFAULT_GRID = GridAnalyzer()
_DEFAULT_FEX = FeatureExtractor()


def extract_image_features(
    roi_arr: Optional[np.ndarray],
    *,
    device_id: Optional[str] = None,
    roi_name: Optional[str] = None,
    geometry: Optional[dict] = None,
    jv_dev: Optional[dict] = None,
) -> Dict[str, Any]:
    """Doc 1 §7 hook.  Returns a FLAT dict of JSON-serializable scalars.

    Guarantees:
      * the viewer's required keys are always present:
        roi_mean, roi_max, roi_std, roi_CV, roi_SNR, roi_gradient
      * all other keys are namespaced (def_/grid_/glcm_/lbp_/wav_/tex_) so they
        never collide with the JV metric keys in §6
      * tolerates roi_arr is None (returns NaN-filled scalars)
      * deterministic and fast (singletons reused across pairs)
    """
    feats: Dict[str, Any] = {}

    gray = to_gray_uint8(roi_arr)
    if gray is None:
        # Required viewer keys must exist even with no image.
        for k in ("roi_mean", "roi_max", "roi_std", "roi_CV", "roi_SNR",
                  "roi_gradient"):
            feats[k] = NAN
        feats.update(flatten_feature_map(_empty_feature_map(
            roi_name or device_id or "roi", _DEFAULT_FEX)))
        return feats

    # --- the six keys the scatter viewer currently reads ------------------
    g = gray.astype(np.float64)
    mean = float(g.mean())
    std = float(g.std())
    feats["roi_mean"] = round(mean, 6)
    feats["roi_max"] = float(g.max())
    feats["roi_std"] = round(std, 6)
    feats["roi_CV"] = round(std / mean, 6) if mean > 1e-9 else NAN
    # SNR: mean over std (a higher value = cleaner ROI).
    feats["roi_SNR"] = round(mean / std, 6) if std > 1e-9 else NAN
    gm, _, _ = _DEFAULT_FEX._gradients(gray)
    feats["roi_gradient"] = round(gm, 6) if gm == gm else NAN

    # --- rich engine features (flattened, namespaced) ---------------------
    fm = analyze_image(roi_arr, image_id=roi_name or device_id or "roi",
                       segmenter=_DEFAULT_SEG, grid=_DEFAULT_GRID,
                       extractor=_DEFAULT_FEX)
    feats.update(flatten_feature_map(fm))

    # Coerce everything to plain JSON-serializable scalars.
    clean: Dict[str, Any] = {}
    for k, v in feats.items():
        if isinstance(v, (np.floating,)):
            v = float(v)
        elif isinstance(v, (np.integer,)):
            v = int(v)
        clean[k] = v
    return clean


__all__ = [
    "DefectSegmenter", "GridAnalyzer", "FeatureExtractor", "Visualizer",
    "analyze_image", "analyze_full", "flatten_feature_map", "make_thumbnail_b64",
    "extract_image_features", "to_gray_uint8",
]
