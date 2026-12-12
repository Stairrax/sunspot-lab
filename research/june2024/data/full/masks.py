import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.morphology import disk, reconstruction


def select(mask, anchor):
    labels, count = ndi.label(mask)
    choices = []
    for i in range(1, count + 1):
        part = labels == i
        if part.sum() < 5:
            continue
        y, x = np.where(part)
        distance = np.min((y - anchor[0]) ** 2 + (x - anchor[1]) ** 2) ** 0.5
        choices.append((distance, i))
    choices.sort()
    if not choices or choices[0][0] > 5:
        return np.zeros_like(mask), "not_found"
    if len(choices) > 1 and choices[1][0] - choices[0][0] < 1:
        return np.zeros_like(mask), "ambiguous"
    part = labels == choices[0][1]
    if part[0].any() or part[-1].any() or part[:, 0].any() or part[:, -1].any():
        return part, "clipped"
    return part, "ok"


def background(a):
    y, x = np.indices(a.shape)
    edge = np.minimum.reduce([y, x, a.shape[0] - 1 - y, a.shape[1] - 1 - x]) < 6
    b = a[edge]
    med = np.median(b)
    return med, 1.4826 * np.median(np.abs(b - med))


def threshold_mask(a, sigma=0.7, contrast=0.12, k=3):
    sm = ndi.gaussian_filter(a, sigma)
    bg, noise = background(sm)
    return sm < bg - max(contrast * bg, k * noise)


def morphology_response(a, sigma, radius):
    sm = ndi.gaussian_filter(a, sigma)
    bg, _ = background(sm)
    return (
        cv2.morphologyEx(
            sm.astype(np.float32),
            cv2.MORPH_CLOSE,
            disk(radius).astype(np.uint8),
            borderType=cv2.BORDER_REFLECT,
        )
        - sm
    ) / bg


def morphology_mask(top, contrast=0.16, opening=1):
    mask = top > contrast
    if opening:
        seed = ndi.binary_erosion(mask, structure=disk(opening))
        mask = reconstruction(
            seed.astype(np.uint8),
            mask.astype(np.uint8),
            method="dilation",
            footprint=ndi.generate_binary_structure(2, 1),
        ).astype(bool)
    return mask
