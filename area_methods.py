import numpy as np
from scipy.ndimage import gaussian_filter, label
from skimage.filters import sobel
from skimage.segmentation import watershed


def component(mask, seed):
    labels, _ = label(mask)
    selected = labels[seed[1], seed[0]]
    if selected == 0:
        raise ValueError('seed_outside_foreground')
    return labels == selected


def measure_areas(image, seed, threshold=0.9, sigma=1.0, marker_radius=2, foreground_mask=None):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or min(image.shape) < 9 or not np.isfinite(image).all():
        raise ValueError('invalid_patch')
    if len(seed) != 2 or any(not isinstance(value, (int, np.integer)) for value in seed):
        raise ValueError('invalid_seed')
    x, y = seed
    if not (0 < x < image.shape[1] - 1 and 0 < y < image.shape[0] - 1):
        raise ValueError('invalid_seed')
    if not (0 < threshold < 1 and np.isfinite(sigma) and sigma >= 0):
        raise ValueError('invalid_parameters')
    if not isinstance(marker_radius, int) or marker_radius < 0:
        raise ValueError('invalid_marker_radius')
    smooth = gaussian_filter(image, sigma=sigma)
    threshold_mask = component(smooth < threshold, seed)
    yy, xx = np.indices(image.shape)
    if foreground_mask is None:
        foreground = (xx - x) ** 2 + (yy - y) ** 2 <= marker_radius ** 2
    else:
        foreground = np.asarray(foreground_mask)
        if foreground.shape != image.shape or foreground.dtype != bool:
            raise ValueError('invalid_foreground_mask')
        if not foreground[y, x] or label(foreground)[1] != 1:
            raise ValueError('foreground_must_be_connected_and_contain_seed')
    border = np.zeros(image.shape, dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    if np.any(foreground & border):
        raise ValueError('foreground_marker_touches_edge')
    if foreground_mask is None and np.any(smooth[foreground] >= threshold):
        raise ValueError('foreground_marker_not_inside_spot')
    if np.any(threshold_mask & border):
        raise ValueError('threshold_reaches_patch_edge')
    background = border & (smooth >= 0.97)
    if background.sum() < 0.25 * border.sum():
        raise ValueError('insufficient_bright_background_markers')
    markers = np.zeros(image.shape, dtype=np.int32)
    markers[background] = 2
    markers[foreground] = 1
    gradient = sobel(smooth)
    watershed_mask = watershed(gradient, markers, connectivity=1) == 1
    inner_ring = np.zeros(image.shape, dtype=bool)
    inner_ring[[1, -2], 1:-1] = True
    inner_ring[1:-1, [1, -2]] = True
    flags = ['manual_outer_boundary_review_required']
    if foreground_mask is not None:
        flags.append('manual_foreground_marker')
    if np.any(smooth[border] < threshold):
        flags.append('dark_structure_on_background_ring')
    if np.any(watershed_mask & inner_ring):
        flags.append('watershed_near_patch_edge')
    masks = {'threshold': threshold_mask, 'watershed': watershed_mask}
    areas = {key: int(mask.sum()) for key, mask in masks.items()}
    union = np.count_nonzero(threshold_mask | watershed_mask)
    metrics = {f'{key}_area_px': value for key, value in areas.items()}
    metrics['intersection_over_union'] = float(np.count_nonzero(threshold_mask & watershed_mask) / union)
    metrics['watershed_minus_threshold_px'] = areas['watershed'] - areas['threshold']
    return masks, metrics, flags
