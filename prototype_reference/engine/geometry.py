import numpy as np


class GeometryError(ValueError):
    def __init__(self, code, message, detail=None):
        super().__init__(message)
        self.code = code
        self.detail = detail


# Allow for rounding in the coordinate, unit conversion and radius-ratio
# operations before subtracting from one. The margin is dimensionless.
LIMB_ROUNDOFF = 16 * np.finfo(np.float64).eps


def weights(h, ix, iy, half=50):
    try:
        values = np.asarray([h["crpix1"], h["crpix2"], h["cdelt1"],
                             h["cdelt2"], h["rsun_obs"]], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise GeometryError("invalid_geometry", "Invalid image geometry metadata", "geometry_header_values") from exc
    if not np.isfinite(values).all():
        raise GeometryError("invalid_geometry", "Non-finite image geometry metadata", "geometry_nonfinite_metadata")
    try:
        position = np.asarray([ix, iy], dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError("invalid_coordinates", "Invalid patch position") from exc
    if not np.isfinite(position).all():
        raise GeometryError("invalid_coordinates", "Non-finite patch position")

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            y, x = np.mgrid[-half:half + 1, -half:half + 1]
            dx = x + position[0] + 1 - values[0]
            dy = y + position[1] + 1 - values[1]
            sx, sy, alpha = np.deg2rad(values[2:] / 3600)
            if not (0 < alpha < np.pi / 2 and sx != 0 and sy != 0):
                raise GeometryError("invalid_geometry", "Invalid image scale or radius", "geometry_scale_radius")
            r2 = (sx * dx)**2 + (sy * dy)**2
            q = np.sin(alpha)
            c = 1 / np.sqrt(1 + r2)
            perspective_ratio = r2 * c * c / q**2
            legacy_ratio = r2 / alpha**2
            u = 1 - perspective_ratio
            legacy_u = 1 - legacy_ratio
            if (np.any(u <= LIMB_ROUNDOFF * np.maximum(1, perspective_ratio))
                    or np.any(legacy_u <= LIMB_ROUNDOFF * np.maximum(1, legacy_ratio))):
                raise GeometryError("limb_window", "Patch reaches or crosses the limb")
            mu = np.sqrt(u)
            distance = c - q * mu
            perspective = 1e6 / (2 * np.pi) * abs(sx * sy) * c**3 * (distance / q)**2 / mu
            legacy_mu = np.sqrt(legacy_u)
            legacy = 1e6 / (2 * np.pi) * abs(sx * sy) / alpha**2 / legacy_mu
    except FloatingPointError as exc:
        raise GeometryError("geometry_numerical", "Numerical error in image geometry", "geometry_arithmetic") from exc

    if any(not np.isfinite(a).all() or np.any(a <= 0) for a in (legacy_mu, legacy, perspective)):
        raise GeometryError("geometry_numerical", "Invalid area weights", "geometry_invalid_weights")
    return legacy_mu, legacy, perspective


def spherical_area(points):
    lon,lat=np.deg2rad(np.asarray(points,float)).T
    v=np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    a=v.mean(axis=0)
    a/=np.linalg.norm(a)
    w=np.roll(v,-1,axis=0)
    top=np.cross(v,w)@a
    bottom=1+(v+w)@a+(v*w).sum(axis=1)
    return abs(np.arctan2(top,bottom).sum())*1e6/np.pi

def on_edge(mask):
    return bool(mask[[0,-1]].any() or mask[:,[0,-1]].any())
