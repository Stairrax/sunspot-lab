import argparse, csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import label

parser = argparse.ArgumentParser()
parser.add_argument('archive', type=Path)
parser.add_argument('--output', type=Path, default=Path('feb_mar_threshold_audit.csv'))
args = parser.parse_args()
archive = args.archive
thresholds = (.55, .60, .65, .70, .75)
chains = {'feb15_49': ('feb', (49,60,40)), 'feb15_57': ('feb',(57,64,44)), 'mar15_5': ('mar',(5,11,3)), 'mar15_2': ('mar',(2,3,2))}
rows=[]
with zipfile.ZipFile(archive) as z:
    for name in sorted(z.namelist()):
        if not name.endswith('candidates.csv'): continue
        block = 'feb' if 'feb15' in name else 'mar'
        frame = int(name.split('frame_')[1][:2])
        table=csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig')))
        for r in table:
            if not r['darkness_x_px']: continue
            cid=int(r['candidate'])
            patch=np.load(io.BytesIO(z.read(name.rsplit('\\',1)[0]+f'\\candidate_{cid}_normalized.npy')),allow_pickle=False).astype(float)
            if not np.isfinite(patch).all(): raise ValueError('nonfinite patch')
            for threshold in thresholds:
                labels,n=label(patch<threshold)
                counts=np.bincount(labels.ravel())
                ids=np.flatnonzero(counts[1:]>=12)+1
                row=dict(block=block,frame=frame,candidate=cid,chain=next((k for k,(b,cs) in chains.items() if b==block and cs[frame-1]==cid),''),threshold=threshold,components=len(ids),status='ok',area_px='',dx_px='',dy_px='',shift_px='')
                if len(ids)!=1: row['status']='component_count'
                else:
                    mask=labels==ids[0]
                    if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any(): row['status']='boundary'
                    else:
                        y,x=np.nonzero(mask);w=1-patch[mask]
                        dx=float(np.average(x,weights=w)+int(r['x0'])-float(r['darkness_x_px']));dy=float(np.average(y,weights=w)+int(r['y0'])-float(r['darkness_y_px']))
                        row.update(area_px=int(mask.sum()),dx_px=dx,dy_px=dy,shift_px=float(np.hypot(dx,dy)))
                        if threshold==.65:
                            assert row['area_px']==int(r['area_mask_px']) and row['shift_px']<1e-8
                rows.append(row)
with args.output.open('x', newline='', encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print('archive sha',hashlib.sha256(archive.read_bytes()).hexdigest())
for t in thresholds:
    sel=[r for r in rows if r['threshold']==t];ok=[r for r in sel if r['status']=='ok'];v=[r['shift_px'] for r in ok];print(t,len(ok),len(sel),np.median(v),max(v),{s:sum(r['status']==s for r in sel) for s in ['component_count','boundary']})
for k in chains:
    print(k)
    for frame in (1,2,3):
        sel=[r for r in rows if r['chain']==k and r['frame']==frame];print(frame,[(r['threshold'],r['area_px'],round(r['shift_px'],4) if r['status']=='ok' else r['status']) for r in sel])
