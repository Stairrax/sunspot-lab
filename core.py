from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.stats import linregress, t
from skimage.measure import EllipseModel, find_contours


@dataclass(frozen=True)
class Spot:
    radius: float = 9.0
    speed: float = 2.0
    y_speed: float = 0.0
    start_x: float = 45.3
    start_y: float = 63.7
    duration: float = 4.0
    growth: float = 0.0
    asymmetry: float = 0.0
    axis_ratio: float = 1.0
    angle: float = 0.0


def render(spot, time, rng, size=128, samples=4, blur=0.6, noise=0.002):
    if spot.radius <= 0 or spot.duration <= 0 or spot.axis_ratio <= 0:
        raise ValueError('Radius, duration and axis ratio must be positive')
    if not 0 <= time <= spot.duration or samples < 1 or noise < 0 or blur < 0:
        raise ValueError('Invalid time or rendering parameters')
    if abs(spot.asymmetry) > 0.9 or spot.growth <= -1:
        raise ValueError('Invalid evolution parameters')
    grid = (np.arange(size * samples) + 0.5) / samples - 0.5
    x, y = np.meshgrid(grid, grid)
    center_x = spot.start_x + spot.speed * time
    center_y = spot.start_y + spot.y_speed * time
    dx, dy = x - center_x, y - center_y
    u = np.cos(spot.angle) * dx + np.sin(spot.angle) * dy
    v = -np.sin(spot.angle) * dx + np.cos(spot.angle) * dy
    fraction = time / spot.duration
    radius = spot.radius * np.sqrt(1 + spot.growth * fraction)
    q = (u / radius) ** 2 + (v / (radius * spot.axis_ratio)) ** 2
    darkness = 0.25 * np.exp(-q / 2) + 0.50 * np.exp(-q / (2 * 0.45 ** 2))
    darkness *= 1 - spot.asymmetry * fraction * np.tanh(dx / radius)
    intensity = 1 - darkness
    if blur:
        intensity = gaussian_filter(intensity, blur * samples, mode='reflect')
    intensity = intensity.reshape(size, samples, size, samples).mean(axis=(1, 3))
    intensity += rng.normal(0, noise, intensity.shape)
    return intensity, (center_x, center_y)


def ellipse_parameters(ellipse):
    if hasattr(ellipse, "axis_lengths"):
        return (*ellipse.center, *ellipse.axis_lengths, ellipse.theta)
    return ellipse.params


def fit_ellipse(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 5:
        raise ValueError('Expected at least five contour points')
    if not np.isfinite(points).all():
        raise ValueError('Non-finite contour')
    origin = points.mean(axis=0)
    scale = float(points.std(axis=0).max())
    if scale <= np.finfo(float).eps:
        raise ValueError('Degenerate contour')
    x, y = ((points - origin) / scale).T
    quadratic = np.column_stack((x * x, x * y, y * y))
    linear = np.column_stack((x, y, np.ones_like(x)))
    s1 = quadratic.T @ quadratic
    s2 = quadratic.T @ linear
    s3 = linear.T @ linear
    transfer = -np.linalg.solve(s3, s2.T)
    constraint = np.array([[0., 0., 2.], [0., -1., 0.], [2., 0., 0.]])
    reduced = np.linalg.solve(constraint, s1 + s2 @ transfer)
    eigenvalues, eigenvectors = np.linalg.eig(reduced)
    candidates = []
    for index in range(3):
        vector = eigenvectors[:, index]
        value = eigenvalues[index]
        if abs(value.imag) > 1e-10 * max(1., abs(value.real)):
            continue
        if np.max(np.abs(vector.imag)) > 1e-10 * max(1., np.max(np.abs(vector.real))):
            continue
        vector = vector.real
        if 4 * vector[0] * vector[2] - vector[1] ** 2 > 0:
            candidates.append(vector)
    if len(candidates) != 1:
        raise ValueError('No unique real ellipse')
    coefficients = candidates[0]
    a, b, c = coefficients
    d, e, f = transfer @ coefficients
    shape = np.array([[a, b / 2], [b / 2, c]])
    center = np.linalg.solve(shape, -np.array([d, e]) / 2)
    level = float(center @ shape @ center - f)
    if abs(level) <= np.finfo(float).eps:
        raise ValueError('Degenerate ellipse')
    values, vectors = np.linalg.eigh(shape / level)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Invalid ellipse axes')
    axes = scale / np.sqrt(values)
    angle = float(np.arctan2(vectors[1, 0], vectors[0, 0]) % np.pi)
    cx, cy = center * scale + origin
    params = (float(cx), float(cy), float(axes[0]), float(axes[1]), angle)
    if not np.isfinite(params).all():
        raise ValueError('Non-finite ellipse parameters')
    if hasattr(EllipseModel, "from_estimate"):
        return EllipseModel(params[:2], params[2:4], params[4])
    ellipse = EllipseModel()
    ellipse.params = params
    return ellipse


def measure_centers(intensity, threshold=0.65, min_pixels=12):
    intensity = np.asarray(intensity, dtype=float)
    if intensity.ndim != 2 or not np.isfinite(intensity).all():
        raise ValueError('Expected a finite 2D image')
    if not 0 < threshold < 1:
        raise ValueError('Threshold must be between zero and one')
    labels, count = label(intensity < threshold)
    objects = [labels == i for i in range(1, count + 1)
               if np.count_nonzero(labels == i) >= min_pixels]
    if len(objects) != 1:
        raise ValueError('Expected exactly one resolved object')
    mask = objects[0]
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError('Object touches image boundary')
    y, x = np.nonzero(mask)
    weights = 1 - intensity[mask]
    centers = {
        'mask': (float(x.mean()), float(y.mean())),
        'darkness': (float(np.average(x, weights=weights)),
                     float(np.average(y, weights=weights))),
    }
    contours = find_contours(mask.astype(float), 0.5)
    contour = max(contours, key=len)
    points = contour[:, ::-1]
    try:
        ellipse = fit_ellipse(points)
        cx, cy, a, b, angle = ellipse_parameters(ellipse)
        residual = float(np.sqrt(np.mean(ellipse.residuals(points) ** 2)))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return centers, int(mask.sum()), 'ellipse_fit_failed'
    if not np.isfinite([cx, cy, a, b, residual]).all() or min(a, b) < 1:
        return centers, int(mask.sum()), 'ellipse_invalid'
    if max(a, b) / min(a, b) > 5 or residual > 1.5:
        return centers, int(mask.sum()), 'ellipse_shape_rejected'
    if not x.min() <= cx <= x.max() or not y.min() <= cy <= y.max():
        return centers, int(mask.sum()), 'ellipse_center_rejected'
    centers['ellipse'] = (float(cx), float(cy))
    return centers, int(mask.sum()), ''


def fit_speed(times, positions, min_points=5):
    times = np.asarray(times, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if times.ndim != 1 or positions.shape != times.shape:
        raise ValueError('Times and positions must be matching vectors')
    if len(times) < min_points or not np.isfinite(times).all() or not np.isfinite(positions).all():
        raise ValueError('Insufficient or non-finite measurements')
    if np.any(np.diff(times) <= 0):
        raise ValueError('Times must be strictly increasing')
    centered = times - times.mean()
    result = linregress(centered, positions)
    residuals = positions - (result.intercept + result.slope * centered)
    width = float(t.ppf(0.975, len(times) - 2) * result.stderr)
    return {
        'speed': float(result.slope),
        'standard_error': float(result.stderr),
        'formal_ci_low': float(result.slope - width),
        'formal_ci_high': float(result.slope + width),
        'residual_rms': float(np.sqrt(np.mean(residuals ** 2))),
        'n': len(times),
    }


def fit_carrington_speed(times_days, longitude_deg):
    longitude = np.rad2deg(np.unwrap(np.deg2rad(longitude_deg)))
    result = fit_speed(times_days, longitude)
    for key in ('speed', 'formal_ci_low', 'formal_ci_high'):
        result[key] += 14.1844
    return result
