from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label

from core import measure_centers


root = Path(__file__).resolve().parent
patch = np.load(root / 'input/candidate_4_normalized.npy', allow_pickle=False)
base, _, _ = measure_centers(patch, .65)
fig, axes = plt.subplots(1, 3, figsize=(11, 4))
for axis, threshold in zip(axes, (.625, .65, .675)):
    labels, _ = label(patch < threshold)
    sizes = np.bincount(labels.ravel())
    ids = np.flatnonzero(sizes[1:] >= 12) + 1
    assert len(ids) == 1
    selected = labels == ids[0]
    centers, area, _ = measure_centers(patch, threshold)
    axis.imshow(patch, origin='lower', cmap='gray', vmin=.2, vmax=1.15)
    axis.contour(selected, levels=[.5], colors='red')
    axis.plot(*base['darkness'], '+', color='cyan', markersize=12, label='Center at 0.65')
    axis.plot(*centers['darkness'], 'x', color='orange', markersize=9, label='Current darkness center')
    distance = np.linalg.norm(np.array(centers['darkness']) - base['darkness'])
    axis.set_title(f'Threshold {threshold}; area {area} px\nDisplacement {distance:.3f} px')
    axis.set_xlabel('x, pixels')
    axis.legend(fontsize=7)
axes[0].set_ylabel('y, pixels')
fig.suptitle('Same HMI image; only segmentation threshold changes (candidate 4, Jan 1 00:00 UTC)')
fig.tight_layout()
fig.savefig(root / 'results/threshold_example.png', dpi=150)
