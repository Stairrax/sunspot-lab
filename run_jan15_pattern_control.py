import argparse
import csv
import json
from pathlib import Path

import astropy.units as u
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sunpy.map
from astropy.coordinates import SkyCoord
from scipy.stats import linregress
from skimage.feature import match_template
from sunpy.coordinates import frames

from run_hmi_pilot import normalize_disk, sha256
from solar_motion import solar_coordinates

ROOT=Path(__file__).resolve().parent
ANCHORS={'target':(2976,2713),'central_left':(2005,2360),'central_right':(2073,2345)}
SIZES=(31,51)
SEARCH=20


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'hmi_data')
    parser.add_argument('--output',type=Path,default=ROOT/'results_jan15_pattern_control')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    seeds=json.loads((ROOT/'jan15_track_seeds.json').read_text())
    wanted={r['sha256'] for r in seeds};files={}
    for p in args.data.rglob('*.fits'):
        h=sha256(p)
        if h in wanted:files[h]=p
    if set(files)!=wanted:raise ValueError('Missing required FITS')
    templates,reference={},{}
    figures={name:plt.subplots(3,5,figsize=(15,9)) for name in ANCHORS}
    for fig,axes in figures.values():
        for ax in axes.flat:ax.set_visible(False)
    rows=[]
    for i,seed in enumerate(seeds):
        m=sunpy.map.Map(str(files[seed['sha256']]))
        if i==0:time0=m.reference_date
        days=float((m.reference_date-time0).to_value(u.day))
        c=m.world_to_pixel(SkyCoord(0*u.arcsec,0*u.arcsec,frame=m.coordinate_frame))
        norm,_,_,_=normalize_disk(np.asarray(m.data,dtype=np.float32),c.x.value,c.y.value,m.rsun_obs.value/abs(m.scale.axis1.value),m.rsun_obs.value/abs(m.scale.axis2.value))
        for name,(sx,sy) in ANCHORS.items():
            if i==0:
                reference[name]=solar_coordinates(m,sx,sy)[:2]
                for size in SIZES:
                    h=size//2;templates[name,size]=norm[sy-h:sy+h+1,sx-h:sx+h+1].copy()
            lon,lat=reference[name]
            point=SkyCoord(lon*u.deg,lat*u.deg,m.rsun_meters,frame=frames.HeliographicCarrington(obstime=m.reference_date,observer=m.observer_coordinate,rsun=m.rsun_meters))
            px,py=m.world_to_pixel(point.transform_to(m.coordinate_frame));cx,cy=int(round(px.value)),int(round(py.value))
            for size in SIZES:
                h=size//2+SEARCH;x0,y0=cx-h,cy-h
                patch=norm[y0:cy+h+1,x0:cx+h+1]
                if not np.isfinite(patch).all():raise ValueError('Invalid patch')
                corr=match_template(patch,templates[name,size]);iy,ix=np.unravel_index(np.argmax(corr),corr.shape)
                yy,xx=np.indices(corr.shape);alt=np.where((xx-ix)**2+(yy-iy)**2>9,corr,-np.inf)
                score=float(corr[iy,ix]);margin=score-float(alt.max())
                boundary=ix in (0,corr.shape[1]-1) or iy in (0,corr.shape[0]-1)
                x,y=x0+ix+size//2,y0+iy+size//2;longitude,latitude,_=solar_coordinates(m,x,y)
                rows.append(dict(frame=i+1,days=days,anchor=name,size=size,score=score,margin=margin,boundary=boundary,auto_pass=score>=.7 and margin>=.05 and not boundary,x=x,y=y,longitude=longitude,latitude=latitude))
                if size==51:
                    ax=figures[name][1].flat[i];ax.set_visible(True);ax.imshow(patch,origin='lower',cmap='gray',vmin=.2,vmax=1.15);ax.plot(x-x0,y-y0,'r+');ax.set_title(f'{i+1}: r={score:.2f}; margin={margin:.2f}',fontsize=9);ax.set_xticks([]);ax.set_yticks([])
        print(f'{i+1}/13',flush=True)
    with (args.output/'matches.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for name,(fig,axes) in figures.items():
        fig.suptitle(name+'; automatic template matches, identity review required');fig.tight_layout();fig.savefig(args.output/(name+'.jpg'),dpi=120);plt.close(fig)
    for name in ANCHORS:
        for size in SIZES:
            group=[r for r in rows if r['anchor']==name and r['size']==size]
            print(name,size,'auto_pass',sum(r['auto_pass'] for r in group),'min score',min(r['score'] for r in group),'boundary',sum(r['boundary'] for r in group))
    (args.output/'protocol.json').write_text(json.dumps(dict(anchors=ANCHORS,sizes=SIZES,search_radius=SEARCH,minimum_correlation=.7,minimum_peak_margin=.05,excluded_peak_radius=3,subpixel=False,visual_review='pending',fits_sha256=[r['sha256'] for r in seeds],script_sha256=sha256(Path(__file__))),indent=2))


if __name__=='__main__':main()
