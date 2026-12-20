from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import find_contours

REFERENCE = Path(__file__).resolve().parents[1] / "prototype_reference"
sys.path.insert(0, str(REFERENCE / "engine"))
import geometry as engine_geometry
import gradient as engine_gradient
import model as engine_model

VERSION = "0.2.1"
GEOMETRY = "reference_legacy"
BASE = {"a": 0.12, "b": 0.16, "radius": 45, "sigma": 0.7,
        "g_sigma": 1.0, "g_rough_contrast": 0.055, "g_slope_min": 0.012}
LIMITS = {"a": (0.01, 0.9), "b": (0.01, 0.9), "radius": (1, 60), "sigma": (0.1, 5),
          "g_sigma": (0.1, 5), "g_rough_contrast": (0.001, 0.9), "g_slope_min": (0.001, 0.9)}
MAX_VARIANTS = 12
METHODS = ("A", "B", "G")


class InputError(ValueError):
    def __init__(self, code, field=None):
        super().__init__(code)
        self.code = code
        self.field = field


def requested_number(raw, code, field, optional=False):
    if optional and raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise InputError(code, field)
    value = number(raw)
    if value is None:
        raise InputError(code, field)
    return value


def validate_variants(trials):
    if not isinstance(trials, list) or len(trials) > MAX_VARIANTS:
        raise InputError("invalid_variants", "variants")
    records = []
    for index, trial in enumerate(trials, 1):
        field = f"variants.{index}"
        if not isinstance(trial, dict):
            raise InputError("invalid_variants", field)
        params = BASE.copy()
        for key, raw in trial.items():
            name = f"{field}.{key}"
            if key not in LIMITS:
                raise InputError("invalid_variants", name)
            value = requested_number(raw, "invalid_variants", name)
            low, high = LIMITS[key]
            if not low <= value <= high or (key == "radius" and not value.is_integer()):
                raise InputError("invalid_variants", name)
            params[key] = int(value) if key == "radius" else value
        records.append(params)
    return records


def number(value):
    try:
        n = float(value)
        return n if isfinite(n) else None
    except (ValueError, TypeError, OverflowError):
        return None


@dataclass(frozen=True)
class SolarGeometry:
    cx: float
    cy: float
    radius: float
    matrix: np.ndarray

    @classmethod
    def from_header(cls, header):
        from astropy import units
        from astropy.wcs import NoConvergence, WCS

        keys = ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "RSUN_OBS")
        if any(key not in header for key in (*keys, "CUNIT1", "CUNIT2", "CTYPE1", "CTYPE2")):
            return None
        if not all(key in header for key in ("CDELT1", "CDELT2")) and not all(
                key in header for key in ("CD1_1", "CD2_2")):
            return None
        if (any(number(header[key]) is None for key in keys)
                or not str(header["CTYPE1"]).startswith("HPLN")
                or not str(header["CTYPE2"]).startswith("HPLT")):
            raise engine_geometry.GeometryError("invalid_geometry", "Invalid solar WCS metadata")
        try:
            wcs = WCS(header, naxis=2)
            center = wcs.all_world2pix([[0, 0]], 0)[0]
            matrix = wcs.pixel_scale_matrix.copy()
            for row, unit in enumerate(wcs.wcs.cunit):
                matrix[row] *= units.Unit(unit).to(units.arcsec)
        except (ValueError, TypeError, NoConvergence) as exc:
            raise engine_geometry.GeometryError("invalid_geometry", "Invalid solar WCS transform") from exc
        except ArithmeticError as exc:
            raise engine_geometry.GeometryError("geometry_numerical", "Numerical error in solar WCS") from exc
        with np.errstate(over="ignore", invalid="ignore"):
            metric = matrix.T @ matrix
        if (not np.isfinite(center).all() or not np.isfinite(metric).all()
                or not np.allclose(metric - np.diag(np.diag(metric)), 0, atol=1e-9)
                or np.any(np.diag(metric) <= 0) or not 0 < float(header["RSUN_OBS"]) < 90 * 3600):
            raise engine_geometry.GeometryError("invalid_geometry", "Invalid WCS scale, radius or axes")
        radius = float(header["RSUN_OBS"]) / float(np.sqrt(metric[0, 0]))
        if not isfinite(radius):
            raise engine_geometry.GeometryError("geometry_numerical", "Numerical error in disk radius")
        return cls(*map(float, center), radius, matrix)

    def reference_header(self):
        scales = np.linalg.norm(self.matrix, axis=0)
        return dict(crpix1=self.cx + 1, crpix2=self.cy + 1,
                    cdelt1=scales[0], cdelt2=scales[1], rsun_obs=self.radius * scales[0])

    def position(self, x, y):
        offsets = np.array([x - self.cx, y - self.cy])
        angles = self.matrix @ offsets
        radius = self.reference_header()["rsun_obs"]
        rho = number(np.linalg.norm(angles) / radius) if radius > 0 else None
        return dict(tx_arcsec=number(angles[0]), ty_arcsec=number(angles[1]), rho=rho)

    def weights(self, ix, iy):
        mu, weights, _ = engine_geometry.weights(self.reference_header(), ix, iy)
        return float(mu[50, 50]), weights


def experimental_segment(image, anchor, p):
    """Parameter sweep using the same operations as the frozen model."""
    middle = engine_model.middle
    a = image.astype(float)
    y, x = np.mgrid[-50:51, -50:51]
    a /= np.median(middle(a)[np.maximum(abs(x), abs(y)) > 42])
    sm = ndi.gaussian_filter(a, p["sigma"])
    bg, _ = engine_model.background(ndi.gaussian_filter(middle(a), p["sigma"]))
    radius = p["radius"]
    work = middle(sm, 50 + 2 * radius).astype(np.float32)
    closed = engine_model.op(engine_model.op(work, radius, True), radius, False)
    mask = (closed - middle(sm)) / bg > p["b"]
    reconstructed = ndi.binary_propagation(ndi.binary_erosion(mask), mask=mask)
    a_mask = engine_model.threshold_mask(middle(a), sigma=p["sigma"], contrast=p["a"])
    return [engine_model.select(m, anchor) for m in (a_mask, reconstructed)]


def segment(frame, x, y, geometry=None, offset=(0, 0), params=None, window=None,
            geometry_issue=None, geometry_detail=None):
    if not all(isfinite(v) for v in (x, y)):
        raise InputError("invalid_coordinates", "x/y")
    height, width = frame.shape
    if not (0 <= x < width and 0 <= y < height):
        raise InputError("invalid_coordinates", "x/y")
    ix, iy = window if window is not None else (round(x), round(y))
    ox, oy = offset
    origin = [ix - 50, iy - 50]
    p = params or BASE
    details = {
        "A": {"contrast": p["a"], "sigma": p["sigma"], "noise_k": 3},
        "B": {"contrast": p["b"], "radius": p["radius"], "sigma": p["sigma"], "opening": 1},
        "G": {"sigma": p["g_sigma"], "directions": 180, "radial_step_px": 0.25, "max_radius_px": 75,
              "rough_contrast": p["g_rough_contrast"], "noise_k": 2.5, "search_band_px": 2.5,
              "slope_min": p["g_slope_min"], "valid_fraction_min": 0.8, "median_window": 5},
    }
    methods = {
        key: {"status": "unavailable", "reason": None, "px": None, "msh": None, "contours": [],
              "parameters": {**details[key], "context_px": 341, "window_px": 101}}
        for key in METHODS
    }
    position = {"mu": None}
    weights = None
    area_reason = geometry_issue or "missing_geometry"
    if geometry:
        try:
            position["mu"], weights = geometry.weights(ix + ox, iy + oy)
            area_reason = None
        except engine_geometry.GeometryError as exc:
            if exc.code == "invalid_coordinates":
                raise InputError(exc.code, "x/y") from exc
            area_reason = exc.code
            geometry_detail = exc.detail
        if area_reason in (None, "limb_window"):
            position.update(geometry.position(x + ox, y + oy))
    result = {"origin": origin, "x": x, "y": y, "disk_x": x + ox, "disk_y": y + oy,
              "position": position, "methods": methods, "geometry": GEOMETRY,
              "area_reason": area_reason, "area_reason_detail": geometry_detail, "neighbours": None}
    if ix < 170 or iy < 170 or ix + 170 >= width or iy + 170 >= height:
        reason = "clipped_context"
    else:
        patch = frame[iy - 170:iy + 171, ix - 170:ix + 171].astype(float)
        reason = None if np.isfinite(patch).all() else "invalid_context"
    if reason is None:
        yy, xx = np.mgrid[-50:51, -50:51]
        central = engine_model.middle(patch)
        if np.median(central[np.maximum(abs(xx), abs(yy)) > 42]) <= 0:
            reason = "invalid_background"
    if reason:
        for method in methods.values():
            method.update(status="rejected", reason=reason)
        return result

    anchor = (y - origin[1], x - origin[0])
    segmentation = (engine_model.segment(patch, anchor) if params is None
                    else experimental_segment(patch, anchor, params))
    components, n = ndi.label(engine_model.threshold_mask(central, sigma=p["sigma"], contrast=p["a"]))
    sizes = np.bincount(components.ravel(), minlength=n + 1)[1:]
    result["neighbours"] = max(0, int(np.count_nonzero(sizes >= 5)) - 1)

    for name, (mask, status) in zip("AB", segmentation):
        method = methods[name]
        method.update(status=status, reason=None if status == "ok" else status)
        if status == "ok":
            method.update(px=int(mask.sum()), msh=float(weights[mask].sum()) if weights is not None else None,
                          area_reason=area_reason, contours=[
                              np.round(points[:, ::-1], 4).tolist() for points in find_contours(mask, 0.5)])
    contour, status = engine_gradient.gradient(
        patch, anchor, sigma=p["g_sigma"], rough_contrast=p["g_rough_contrast"], slope_min=p["g_slope_min"])
    method = methods["G"]
    if status == "ok":
        cy, cx, radii = contour
        theta = np.arange(len(radii)) * 2 * np.pi / len(radii)
        points = np.column_stack([cx + np.cos(theta) * radii, cy + np.sin(theta) * radii])
        if not np.isfinite(points).all():
            status = "segmentation_numerical"
        elif points.min() <= 0 or points.max() >= 100:
            status = "clipped"
        else:
            method.update(px=float(engine_gradient.area(contour)),
                          msh=float(engine_gradient.area(contour, weights)) if weights is not None else None,
                          area_reason=area_reason, contours=[np.round(np.vstack([points, points[0]]), 4).tolist()])
    method.update(status=status, reason=None if status == "ok" else status)
    return result


def catalog_fraction(total, umbra):
    if total is None or umbra is None or total <= 0 or not 0 <= umbra <= total:
        return None
    return 1 - umbra / total


def reconcile(area, mu, total, umbra, coefficients, catalogue_s=None):
    fraction = catalogue_s if catalogue_s is not None else catalog_fraction(total, umbra)
    values = {}
    for model, (k0, k1, k2, k3) in coefficients.items():
        if area is None or area <= 0 or (k2 and mu is None) or (k3 and fraction is None):
            values[model] = None
        else:
            values[model] = area * (k0 + k1 * log(area / 20) +
                                    k2 * (1 - (mu or 0)) + k3 * (fraction or 0))
    return values, fraction
