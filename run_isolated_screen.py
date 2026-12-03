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
from scipy.ndimage import label, center_of_mass
import sunpy.map
from sunpy.coordinates import frames

from component_centers import measure_component
from run_hmi_pilot import normalize_disk
from solar_motion import solar_coordinates


ROOT = Path(__file__).resolve().parent
TARGETS = {'candidate_4': (1883.4545454545455,1248.030303030303),
           'candidate_19': (2125.3333333333335,1325.6333333333334)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=ROOT/'hmi_data')
    parser.add_argument('--output',type=Path,default=ROOT/'results_isolated_screen')
    args=parser.parse_args()
    out=args.output/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    configs=json.loads((ROOT/'coordinate_seeds.json').read_text())
    fig,axes=plt.subplots(2,len(configs),figsize=(21,7))
    reference={}
    rows=[]
    for number,config in enumerate(configs):
        paths=list(args.input.rglob(config['file']))
        if len(paths)!=1 or hashlib.sha256(paths[0].read_bytes()).hexdigest()!=config['sha256']:
            raise ValueError('Missing, duplicate, or changed input FITS')
        solar_map=sunpy.map.Map(paths[0])
        h=solar_map.meta
        if int(h['quality'])!=0:
            raise ValueError('Nonzero QUALITY')
        norm,_,_,_=normalize_disk(np.asarray(solar_map.data,dtype=np.float32),h['crpix1']-1,h['crpix2']-1,
                                 h['rsun_obs']/abs(h['cdelt1']),h['rsun_obs']/abs(h['cdelt2']))
        for target_number,(name,(start_x,start_y)) in enumerate(TARGETS.items()):
            if number==0:
                reference[name]=solar_coordinates(solar_map,start_x,start_y)[:2]
            lon,lat=reference[name]
            point=SkyCoord(lon*u.deg,lat*u.deg,h['rsun_ref']*u.m,
                           frame=frames.HeliographicCarrington(obstime=solar_map.reference_date,
                           observer=solar_map.observer_coordinate,rsun=solar_map.rsun_meters))
            px,py=solar_map.world_to_pixel(point.transform_to(solar_map.coordinate_frame))
            x0,y0=int(round(px.value))-40,int(round(py.value))-40
            patch=norm[y0:y0+81,x0:x0+81]
            if patch.shape!=(81,81) or not np.isfinite(patch).all():
                raise ValueError('Invalid search window')
            labels,count=label(patch<.65)
            sizes=np.bincount(labels.ravel())
            options=[]
            for component in range(1,count+1):
                if sizes[component]<12:
                    continue
                cy,cx=center_of_mass(labels==component)
                distance=float(np.hypot(cx+x0-px.value,cy+y0-py.value))
                if distance<=25:
                    options.append((component,cx,cy,distance))
            row=dict(target=name,frame=number+1,file=config['file'],time_utc=solar_map.reference_date.utc.isot,
                     predicted_x=float(px.value),predicted_y=float(py.value),candidates_in_gate=len(options),
                     status='no_candidate' if not options else 'ambiguous',area_px='',x_px='',y_px='',
                     seed_x='',seed_y='',distance_px='',neighbors='',ellipse_status='')
            ax=axes[target_number,number]
            ax.imshow(patch,origin='lower',cmap='gray',vmin=.2,vmax=1.15)
            ax.plot(px.value-x0,py.value-y0,'+',color='cyan')
            ax.add_patch(plt.Circle((px.value-x0,py.value-y0),25,fill=False,color='cyan',linewidth=.6))
            if len(options)==1:
                component,cx,cy,distance=options[0]
                selected=labels==component
                seed_y,seed_x=np.unravel_index(np.argmin(np.where(selected,patch,np.inf)),patch.shape)
                centers,area,info=measure_component(patch,(seed_x,seed_y))
                row.update(status='unique_candidate',area_px=area,x_px=centers['darkness'][0]+x0,
                           y_px=centers['darkness'][1]+y0,seed_x=int(seed_x+x0),seed_y=int(seed_y+y0),
                           distance_px=distance,neighbors=json.dumps(info['neighbor_areas_px']),ellipse_status=info['ellipse_status'])
                ax.contour(selected,levels=[.5],colors='red',linewidths=.8)
            ax.set_title(f'{name}; frame {number+1}\n{row["status"]}',fontsize=9)
            rows.append(row)
        print(f'Frames: {number+1}/{len(configs)}',flush=True)
    fig.suptitle('Morphology screening before speed estimation; cyan: fixed Carrington prediction and 25 px gate')
    fig.tight_layout()
    fig.savefig(out/'screening.png',dpi=140)
    fig.savefig(out/'screening.svg')
    plt.close(fig)
    with (out/'screening.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'protocol.json').write_text(json.dumps(dict(threshold=.65,min_component_pixels=12,
        gate_radius_px=25,window_size_px=81,prediction='constant Carrington longitude and latitude from first frame',
        speed_estimation=False,targets=TARGETS,inputs=configs),indent=2))
    print(out)


if __name__=='__main__':
    main()
