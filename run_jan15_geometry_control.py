import argparse
import csv
import json
from pathlib import Path

import astropy.units as u
import numpy as np
import sunpy.map
from astropy.coordinates import SkyCoord
from astropy.time import Time
from scipy.stats import linregress
from sunpy.coordinates import frames

from core import measure_centers
from run_hmi_pilot import normalize_disk, sha256
from solar_motion import solar_coordinates

ROOT=Path(__file__).resolve().parent


def summarize(days,longitude):
    longitude=np.rad2deg(np.unwrap(np.deg2rad(longitude)))
    fit=linregress(days,longitude)
    residual=longitude-(fit.intercept+fit.slope*days)
    return dict(speed=float(fit.slope+14.1844),formal_se=float(fit.stderr),residual_rms_deg=float(np.sqrt(np.mean(residual**2))),residuals_deg=residual.tolist())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'hmi_data')
    parser.add_argument('--output',type=Path,default=ROOT/'results_jan15_geometry_control.json')
    args=parser.parse_args()
    seeds=json.loads((ROOT/'jan15_track_seeds.json').read_text())
    wanted={r['sha256'] for r in seeds}
    files={}
    for p in args.data.rglob('*.fits'):
        h=sha256(p)
        if h in wanted:files[h]=p
    if set(files)!=wanted:raise ValueError('Missing required FITS')
    with (ROOT/'docs/jan15_track/coordinates.csv').open() as stream:
        targets=[r for r in csv.DictReader(stream) if r['method']=='darkness' and r['threshold']=='0.65']
    days=(Time([r['reference_time'] for r in targets])-Time(targets[0]['reference_time'])).to_value(u.day)
    observed_lon=np.array([float(r['carrington_longitude_deg']) for r in targets])
    observed_lat=np.array([float(r['latitude_deg']) for r in targets])
    fit=linregress(days,np.rad2deg(np.unwrap(np.deg2rad(observed_lon))))
    exact, rendered, flat, diagnostics=[],[],[],[]
    for i,(seed,target) in enumerate(zip(seeds,targets)):
        m=sunpy.map.Map(str(files[seed['sha256']]))
        expected_lon=fit.intercept+fit.slope*days[i]
        point=SkyCoord(expected_lon*u.deg,observed_lat.mean()*u.deg,m.rsun_meters,frame=frames.HeliographicCarrington(obstime=m.reference_date,observer=m.observer_coordinate,rsun=m.rsun_meters))
        px,py=m.world_to_pixel(point.transform_to(m.coordinate_frame))
        exact.append(solar_coordinates(m,px.value,py.value)[0])
        ix,iy=int(np.floor(px.value)),int(np.floor(py.value))
        yy,xx=np.mgrid[iy-20:iy+21,ix-20:ix+21]
        fake=np.zeros_like(xx,dtype=float)
        for dy in [-.375,-.125,.125,.375]:
            for dx in [-.375,-.125,.125,.375]:
                fake+=(1-.75*np.exp(-((xx+dx-px.value)**2+(yy+dy-py.value)**2)/(2*5**2)))/16
        centers,_,_=measure_centers(fake,.65)
        fx,fy=centers['darkness'];rendered.append(solar_coordinates(m,fx+ix-20,fy+iy-20)[0])
        center=m.world_to_pixel(SkyCoord(0*u.arcsec,0*u.arcsec,frame=m.coordinate_frame))
        rx=m.rsun_obs.to_value(u.arcsec)/abs(m.scale.axis1.to_value(u.arcsec/u.pix));ry=m.rsun_obs.to_value(u.arcsec)/abs(m.scale.axis2.to_value(u.arcsec/u.pix))
        data=np.asarray(m.data,dtype=np.float32)
        norm,_,_,_=normalize_disk(data,center.x.value,center.y.value,rx,ry)
        x0,y0,x1,y1=seed['box']
        tx,ty=[int(round(v)) for v in seed['expected_darkness']]
        background=float(data[ty,tx]/norm[ty,tx])
        alternate=data[y0:y1,x0:x1]/background
        centers,_,_=measure_centers(alternate,.65)
        ax,ay=centers['darkness'];flat.append(solar_coordinates(m,ax+x0,ay+y0)[0])
        diagnostics.append(dict(frame=i+1,expected_lon=expected_lon,projected_x=float(px.value),projected_y=float(py.value),observed_minus_model_x=float(target['x_px'])-px.value,observed_minus_model_y=float(target['y_px'])-py.value,obs_vr=m.meta.get('obs_vr'),date_minus_reference_s=float((m.date-m.reference_date).to_value(u.s))))
        print(f'{i+1}/13',flush=True)
    result=dict(observed=summarize(days,observed_lon),exact_coordinate_control=summarize(days,exact),fixed_gaussian_control=summarize(days,rendered),constant_background_per_patch=summarize(days,flat),frames=diagnostics,limits='Gaussian is a numerical control with fixed sigma=5 px, contrast=.75, 4x4 pixel integration, no noise or PSF, no physical spot evolution. It is not a calibrated solar model. Constant background control removes only radial normalization gradient within each fixed patch. Shared FITS WCS is not independently calibrated.')
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2))


if __name__=='__main__':main()
