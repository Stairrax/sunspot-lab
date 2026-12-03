import numpy as np


CARRINGTON_RATE = 14.1844


def solar_coordinates(solar_map, x, y):
    import astropy.units as u
    from sunpy.coordinates import frames

    point = solar_map.pixel_to_world(x * u.pix, y * u.pix)
    target = frames.HeliographicCarrington(
        obstime=solar_map.reference_date, observer=solar_map.observer_coordinate,
        rsun=solar_map.rsun_meters)
    surface = point.transform_to(target)
    if not np.all(np.isfinite([surface.lon.deg, surface.lat.deg])):
        raise ValueError('Center does not intersect the solar surface')
    restored = surface.transform_to(solar_map.coordinate_frame)
    px, py = solar_map.world_to_pixel(restored)
    error = float(np.hypot(px.value - x, py.value - y))
    if error > 1e-5:
        raise ValueError('Coordinate round-trip failed')
    return float(surface.lon.deg), float(surface.lat.deg), error


def fit_rotation(days, longitudes):
    days = np.asarray(days, dtype=float)
    longitudes = np.asarray(longitudes, dtype=float)
    if days.ndim != 1 or days.shape != longitudes.shape or len(days) < 3:
        raise ValueError('At least three paired observations are required')
    if not np.all(np.isfinite(days)) or not np.all(np.isfinite(longitudes)):
        raise ValueError('Observations must be finite')
    if np.any(np.diff(days) <= 0):
        raise ValueError('Observation times must increase strictly')
    unwrapped = np.rad2deg(np.unwrap(np.deg2rad(longitudes)))
    centered = days - days.mean()
    slope = float(centered @ (unwrapped - unwrapped.mean()) / (centered @ centered))
    prediction = unwrapped.mean() + slope * centered
    residual = unwrapped - prediction
    variance = float(residual @ residual / (len(days) - 2))
    return dict(carrington_drift_deg_day=slope, sidereal_deg_day=slope + CARRINGTON_RATE,
                formal_se_deg_day=float(np.sqrt(variance / (centered @ centered))),
                residual_rms_deg=float(np.sqrt(np.mean(residual**2))),
                longitude_unwrapped=unwrapped.tolist(), prediction=prediction.tolist())
