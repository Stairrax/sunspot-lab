from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label

root=Path(__file__).resolve().parent
patch=np.load(root/'results/frame_05_patch.npy',allow_pickle=False)
fig,axes=plt.subplots(1,2,figsize=(10,4.5))
for axis,threshold in zip(axes,(.65,.675)):
    labels,_=label(patch<threshold)
    areas=np.bincount(labels.ravel())
    ids=np.flatnonzero(areas[1:]>=12)+1
    axis.imshow(patch,origin='lower',cmap='gray',vmin=.2,vmax=1.15)
    for component,color in zip(ids,('red','cyan','yellow')):
        mask=labels==component
        axis.contour(mask,levels=[.5],colors=color,linewidths=1)
        yy,xx=np.nonzero(mask)
        axis.text(xx.mean(),yy.mean(),str(int(areas[component])),color=color)
    axis.set(title=f'Threshold {threshold}; {len(ids)} resolved components',xlabel='Local x, pixels',ylabel='Local y, pixels')
fig.suptitle('01 Jan 16:00 UTC: same image; threshold changes component connectivity')
fig.tight_layout()
fig.savefig(root/'results/ambiguity_1600.png',dpi=150)
