import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sunpy.map
from sunpy.coordinates import frames
from skimage.feature import match_template

from run_hmi_pilot import normalize_disk
from solar_motion import solar_coordinates, fit_rotation


ROOT=Path(__file__).resolve().parent
ANCHORS={'upper':(1759,2495),'left':(1717,2470),'lower':(1757,2454)}
SIZES=(11,15,19)
SEARCH_RADIUS=12
VISUAL_LAST_FRAME={'upper':5,'left':5,'lower':2}


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=ROOT/'hmi_data')
    parser.add_argument('--output',type=Path,default=ROOT/'results_neighbor_registration')
    args=parser.parse_args()
    out=args.output/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    configs=json.loads((ROOT/'jan08_track_seeds.json').read_text())
    with (ROOT/'docs/jan08_track/coordinates.csv').open(encoding='utf-8-sig') as stream:
        target={int(r['frame']):r for r in csv.DictReader(stream) if r['method']=='darkness' and r['threshold']=='0.65'}
    templates,reference={},{}
    rows=[]
    fig,axes=plt.subplots(3,7,figsize=(18,8))
    for number,config in enumerate(configs,1):
        paths=list(args.input.rglob(config['file']))
        if len(paths)!=1 or hashlib.sha256(paths[0].read_bytes()).hexdigest()!=config['sha256']:
            raise ValueError('Missing, duplicate, or changed FITS')
        m=sunpy.map.Map(paths[0]);h=m.meta
        if int(h['quality'])!=0 or m.reference_date.utc.isot!=target[number]['time_utc']:
            raise ValueError('QUALITY or time mismatch')
        norm,_,_,_=normalize_disk(np.asarray(m.data,dtype=np.float32),h['crpix1']-1,h['crpix2']-1,h['rsun_obs']/abs(h['cdelt1']),h['rsun_obs']/abs(h['cdelt2']))
        for anchor_index,(name,(ax,ay)) in enumerate(ANCHORS.items()):
            if number==1:
                reference[name]=solar_coordinates(m,ax,ay)[:2]
                for size in SIZES:
                    radius=size//2
                    templates[name,size]=norm[ay-radius:ay+radius+1,ax-radius:ax+radius+1].copy()
            lon,lat=reference[name]
            point=SkyCoord(lon*u.deg,lat*u.deg,m.rsun_meters,frame=frames.HeliographicCarrington(obstime=m.reference_date,observer=m.observer_coordinate,rsun=m.rsun_meters))
            px,py=m.world_to_pixel(point.transform_to(m.coordinate_frame))
            cx,cy=int(round(px.value)),int(round(py.value))
            for size in SIZES:
                half=size//2+SEARCH_RADIUS
                x0,y0=cx-half,cy-half
                patch=norm[y0:cy+half+1,x0:cx+half+1]
                if not np.isfinite(patch).all():raise ValueError('Invalid registration window')
                corr=match_template(patch,templates[name,size],pad_input=False)
                iy,ix=np.unravel_index(np.argmax(corr),corr.shape)
                score=float(corr[iy,ix])
                yy,xx=np.indices(corr.shape)
                alternate=np.where((xx-ix)**2+(yy-iy)**2>9,corr,-np.inf)
                margin=score-float(alternate.max())
                boundary=ix in (0,corr.shape[1]-1) or iy in (0,corr.shape[0]-1)
                accepted=score>=.7 and margin>=.05 and not boundary
                x,y=x0+ix+size//2,y0+iy+size//2
                measured_lon,measured_lat,_=solar_coordinates(m,x,y)
                rows.append(dict(frame=number,anchor=name,template_size=size,days=float(target[number]['days']),
                                 correlation=score,peak_margin=margin,boundary=boundary,auto_pass=accepted,
                                 visual_pass=number<=VISUAL_LAST_FRAME[name],accepted=accepted and number<=VISUAL_LAST_FRAME[name],
                                 x_px=x,y_px=y,longitude=measured_lon,latitude=measured_lat,
                                 target_latitude=float(target[number]['latitude_deg']),
                                 latitude_difference=float(target[number]['latitude_deg'])-measured_lat))
                if size==15:
                    a=axes[anchor_index,number-1]
                    a.imshow(patch,origin='lower',cmap='gray',vmin=.3,vmax=1.1)
                    a.plot(x-x0,y-y0,'+',color='red' if accepted else 'orange')
                    a.set_title(f'{name} {number}\nr={score:.2f}; {"auto pass" if accepted else "auto flag"}',fontsize=9)
                    a.set_xticks([]);a.set_yticks([])
        print(f'Frames: {number}/7',flush=True)
    summaries=[]
    for name in ANCHORS:
        for size in SIZES:
            group=[r for r in rows if r['anchor']==name and r['template_size']==size]
            accepted=[r for r in group if r['accepted']]
            valid=len(accepted)>=4 and [r['frame'] for r in accepted]==list(range(1,len(accepted)+1))
            summaries.append(dict(anchor=name,template_size=size,auto_pass_frames=sum(r['auto_pass'] for r in group),accepted_frames=len(accepted),complete=len(accepted)==7,
                fit_frames=','.join(str(r['frame']) for r in accepted) if valid else '',
                latitude_drift_deg_day=fit_rotation([r['days'] for r in accepted],[r['latitude'] for r in accepted])['carrington_drift_deg_day'] if valid else None,
                relative_latitude_drift_deg_day=fit_rotation([r['days'] for r in accepted],[r['latitude_difference'] for r in accepted])['carrington_drift_deg_day'] if valid else None))
    fig.suptitle('Fixed first-frame intensity templates; controls are not assumed stationary')
    fig.tight_layout();fig.savefig(out/'registration_review.png',dpi=120);plt.close(fig)
    write_csv(out/'matches.csv',rows);write_csv(out/'summary.csv',summaries)
    (out/'protocol.json').write_text(json.dumps(dict(anchors=ANCHORS,template_sizes=SIZES,search_radius_px=SEARCH_RADIUS,
        min_correlation=.7,min_peak_margin=.05,visual_last_frame=VISUAL_LAST_FRAME,excluded_peak_radius_px=3,subpixel=False,
        source_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('run_neighbor_registration.py','jan08_track_seeds.json','docs/jan08_track/coordinates.csv')}),indent=2))
    print(summaries);print(out)


if __name__=='__main__':main()
