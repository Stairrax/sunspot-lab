import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np
import sunpy.map
from sunpy.coordinates import frames

from core import measure_centers
from solar_motion import solar_coordinates, fit_rotation


ROOT = Path(__file__).resolve().parent


def slope(days, values):
    return fit_rotation(days, values)['carrington_drift_deg_day']


def independent_latitude(solar_map, x, y):
    tx,ty = solar_map.wcs.pixel_to_world_values(x,y)
    tx = np.deg2rad((tx+180)%360-180)
    ty = np.deg2rad(ty)
    distance = float(solar_map.meta['dsun_obs'])
    radius = float(solar_map.meta['rsun_ref'])
    b0 = np.deg2rad(float(solar_map.meta['crlt_obs']))
    q = np.cos(ty)*np.cos(tx)
    ray = distance*q-np.sqrt(radius**2-distance**2*(1-q*q))
    north = ray*np.sin(ty)
    toward_observer = distance-ray*q
    return float(np.rad2deg(np.arcsin((north*np.cos(b0)+toward_observer*np.sin(b0))/radius)))


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,nargs='+',default=[ROOT/'hmi_data'])
    parser.add_argument('--output',type=Path,default=ROOT/'results_latitude_check')
    args=parser.parse_args()
    out=args.output/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    source=ROOT/'docs/jan08_track/coordinates.csv'
    with source.open(encoding='utf-8-sig') as stream:
        data=list(csv.DictReader(stream))
    baseline=sorted([r for r in data if r['method']=='darkness' and float(r['threshold'])==.65],key=lambda r:int(r['frame']))
    configs=json.loads((ROOT/'jan08_track_seeds.json').read_text())
    if len(configs)!=7 or len(baseline)!=7 or [int(r['frame']) for r in baseline]!=list(range(1,8)):
        raise ValueError('Expected seven distinct baseline frames')
    fixed_lat=float(baseline[0]['latitude_deg'])
    controls,toys,metadata=[],[],[]
    for config,row in zip(configs,baseline):
        paths={p.resolve() for directory in args.input for p in directory.rglob(config['file'])}
        if len(paths)!=1:
            raise ValueError('Expected exactly one FITS per frame')
        path=paths.pop()
        if hashlib.sha256(path.read_bytes()).hexdigest()!=config['sha256']:
            raise ValueError('Input hash mismatch')
        m=sunpy.map.Map(path)
        if int(m.meta['quality'])!=0:
            raise ValueError('Nonzero QUALITY')
        if m.reference_date.utc.isot != row['time_utc']:
            raise ValueError('Coordinate table time does not match FITS')
        lon=float(row['carrington_lon_deg'])
        observed_lat=float(row['latitude_deg'])
        x,y=float(row['x_px']),float(row['y_px'])
        independent=independent_latitude(m,x,y)
        point=SkyCoord(lon*u.deg,fixed_lat*u.deg,m.rsun_meters,
                       frame=frames.HeliographicCarrington(obstime=m.reference_date,observer=m.observer_coordinate,rsun=m.rsun_meters))
        px,py=m.world_to_pixel(point.transform_to(m.coordinate_frame))
        recovered=solar_coordinates(m,px.value,py.value)[1]
        controls.append(dict(frame=row['frame'],days=float(row['days']),observed_lat=observed_lat,
                             independent_lat=independent,independent_difference_deg=independent-observed_lat,
                             input_lat=fixed_lat,recovered_lat=recovered,error_deg=recovered-fixed_lat,
                             fixed_lat_x=float(px.value),fixed_lat_y=float(py.value),observed_x=x,observed_y=y,
                             displacement_from_fixed_lat_px=float(np.hypot(x-px.value,y-py.value))))
        metadata.append(dict(frame=row['frame'],reference_time_utc=m.reference_date.utc.isot,
                             **{k:float(m.meta[k]) for k in ('crpix1','crpix2','crota2','crlt_obs','crln_obs','dsun_obs','rsun_ref','cdelt1','cdelt2')}))
        x0,y0=int(np.floor(px.value))-24,int(np.floor(py.value))-24
        grid=(np.arange(49*4)+.5)/4-.5
        xx,yy=np.meshgrid(grid+x0,grid+y0)
        dx,dy=xx-px.value,yy-py.value
        for asymmetry in (0.,-.6,.6):
            darkness=.75*np.exp(-(dx*dx+dy*dy)/(2*3.0**2))
            darkness*=1+asymmetry*float(row['days'])*np.tanh(dy/3.0)
            image=(1-darkness).reshape(49,4,49,4).mean(axis=(1,3))
            centers,area,reason=measure_centers(image,.65)
            for method,(cx,cy) in centers.items():
                latitude=solar_coordinates(m,cx+x0,cy+y0)[1]
                toys.append(dict(frame=row['frame'],days=float(row['days']),asymmetry=asymmetry,method=method,
                                 true_lat=fixed_lat,measured_lat=latitude,error_deg=latitude-fixed_lat,area_px=area))
    days=[r['days'] for r in controls]
    summaries=[]
    for threshold in (.6,.625,.65,.675,.7):
        for method in ('mask','darkness','ellipse'):
            group=sorted([r for r in data if r['method']==method and float(r['threshold'])==threshold and r['available']=='True'],key=lambda r:float(r['days']))
            summaries.append(dict(threshold=threshold,method=method,n=len(group),latitude_drift_deg_day=slope([float(r['days']) for r in group],[float(r['latitude_deg']) for r in group])))
    toy_summary=[]
    for asymmetry in (0.,-.6,.6):
        for method in ('mask','darkness','ellipse'):
            group=[r for r in toys if r['asymmetry']==asymmetry and r['method']==method]
            toy_summary.append(dict(asymmetry=asymmetry,method=method,n=len(group),latitude_drift_deg_day=slope([r['days'] for r in group],[r['measured_lat'] for r in group])))
    summary=dict(control_drift_deg_day=slope(days,[r['recovered_lat'] for r in controls]),
                 max_control_error_deg=max(abs(r['error_deg']) for r in controls),
                 max_independent_difference_deg=max(abs(r['independent_difference_deg']) for r in controls),
                 independent_observed_drift_deg_day=slope(days,[r['independent_lat'] for r in controls]),
                 final_displacement_from_fixed_lat_px=controls[-1]['displacement_from_fixed_lat_px'])
    if summary['max_control_error_deg']>1e-7 or summary['max_independent_difference_deg']>1e-7:
        raise ValueError('Geometry validation failed')
    write_csv(out/'geometry.csv',controls)
    write_csv(out/'metadata.csv',metadata)
    write_csv(out/'observed_drift.csv',summaries)
    write_csv(out/'synthetic_centers.csv',toys)
    write_csv(out/'synthetic_summary.csv',toy_summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'provenance.json').write_text(json.dumps({name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ('run_latitude_check.py','jan08_track_seeds.json','docs/jan08_track/coordinates.csv','solar_motion.py','core.py')},indent=2))
    print(json.dumps(summary,indent=2))
    print(toy_summary)
    print(out)


if __name__=='__main__':
    main()
