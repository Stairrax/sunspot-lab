import numpy as np
from scipy.ndimage import label

from core import measure_centers


def measure_component(intensity, seed, threshold=0.65, min_pixels=12):
    image = np.asarray(intensity, dtype=float)
    point = np.asarray(seed, dtype=float)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError('Expected a finite 2D image')
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError('Expected a finite x,y seed')
    if not 0 < threshold < 1 or min_pixels < 1:
        raise ValueError('Invalid segmentation parameters')
    x, y = np.floor(point + 0.5).astype(int)
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        raise ValueError('Seed outside image')
    labels, _ = label(image < threshold)
    selected = int(labels[y, x])
    if selected == 0:
        raise ValueError('Seed is not inside a dark component')
    counts = np.bincount(labels.ravel())
    if counts[selected] < min_pixels:
        raise ValueError('Seed component is too small')
    mask = labels == selected
    isolated = np.where(mask, image, 1.0)
    centers, area, reason = measure_centers(isolated, threshold, min_pixels)
    neighbors = [int(counts[i]) for i in range(1, len(counts)) if i != selected and counts[i] >= min_pixels]
    return centers, area, {'ellipse_status': reason or 'ok', 'neighbor_areas_px': sorted(neighbors, reverse=True),
                           'has_resolved_neighbors': bool(neighbors), 'seed_pixel': [int(x), int(y)]}
