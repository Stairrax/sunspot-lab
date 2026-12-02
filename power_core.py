from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from core import render as render_reference


@lru_cache(maxsize=8)
def pixel_grid(size, samples):
    grid = (np.arange(size * samples) + 0.5) / samples - 0.5
    grid.setflags(write=False)
    return grid


def render_fast(spot, time, rng, size=128, samples=4, blur=0.6, noise=0.002):
    if spot.angle != 0:
        return render_reference(spot, time, rng, size, samples, blur, noise)
    if spot.radius <= 0 or spot.duration <= 0 or spot.axis_ratio <= 0:
        raise ValueError('Radius, duration and axis ratio must be positive')
    if not 0 <= time <= spot.duration or samples < 1 or noise < 0 or blur < 0:
        raise ValueError('Invalid time or rendering parameters')
    if abs(spot.asymmetry) > 0.9 or spot.growth <= -1:
        raise ValueError('Invalid evolution parameters')
    grid = pixel_grid(size, samples)
    center_x = spot.start_x + spot.speed * time
    center_y = spot.start_y + spot.y_speed * time
    fraction = time / spot.duration
    radius = spot.radius * np.sqrt(1 + spot.growth * fraction)
    dx = (grid - center_x) / radius
    dy = (grid - center_y) / (radius * spot.axis_ratio)
    asymmetry = 1 - spot.asymmetry * fraction * np.tanh(dx)
    darkness = np.zeros((size, size))
    for amplitude, width in ((0.25, 1.0), (0.50, 0.45)):
        x_profile = np.exp(-dx ** 2 / (2 * width ** 2)) * asymmetry
        y_profile = np.exp(-dy ** 2 / (2 * width ** 2))
        if blur:
            x_profile = gaussian_filter1d(x_profile, blur * samples, mode='reflect')
            y_profile = gaussian_filter1d(y_profile, blur * samples, mode='reflect')
        x_profile = x_profile.reshape(size, samples).mean(axis=1)
        y_profile = y_profile.reshape(size, samples).mean(axis=1)
        darkness += amplitude * np.outer(y_profile, x_profile)
    intensity = 1 - darkness
    intensity += rng.normal(0, noise, intensity.shape)
    return intensity, (center_x, center_y)
