import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / 'docs' / 'feb_mar_results'
GEOMETRY_KEYS = ('CRLN_OBS', 'CRLT_OBS', 'DSUN_OBS', 'RSUN_REF', 'RSUN_OBS',
                 'CROTA2', 'CDELT1', 'CDELT2', 'CRPIX1', 'CRPIX2')
CARRINGTON_RATE = 14.1844


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values)**2)))


def unwrap(values):
    return np.rad2deg(np.unwrap(np.deg2rad(values)))


def sphere(x, y, header):
    angle = np.deg2rad(header['CROTA2'])
    u = (x + 1 - header['CRPIX1']) * header['CDELT1']
    v = (y + 1 - header['CRPIX2']) * header['CDELT2']
    X = np.deg2rad((u*np.cos(angle) - v*np.sin(angle))/3600)
    Y = np.deg2rad((u*np.sin(angle) + v*np.cos(angle))/3600)
    D, R = header['DSUN_OBS'], header['RSUN_REF']
    B = np.deg2rad(header['CRLT_OBS'])
    q = 1 + X*X + Y*Y
    discriminant = R*R*q - D*D*(X*X + Y*Y)
    if np.any(discriminant < 0):
        raise ValueError('Line of sight misses solar surface')
    root = np.sqrt(discriminant)
    k = (D-root)/q
    xx, yy = k*X, k*Y
    zz = (D*(X*X + Y*Y) + root)/q
    longitude = (header['CRLN_OBS'] + np.rad2deg(np.arctan2(xx, zz*np.cos(B)-yy*np.sin(B)))) % 360
    latitude = np.rad2deg(np.arcsin(np.clip((yy*np.cos(B)+zz*np.sin(B))/R, -1, 1)))
    return np.array([longitude, latitude])


def coords(x, y, header):
    lon, lat = sphere(x, y, header)
    a = np.deg2rad(header['CROTA2'])
    dx = (x+1-header['CRPIX1'])*header['CDELT1']
    dy = (y+1-header['CRPIX2'])*header['CDELT2']
    xi, eta = np.deg2rad(np.array([np.cos(a)*dx-np.sin(a)*dy,
                                    np.sin(a)*dx+np.cos(a)*dy])/3600)
    tx = np.rad2deg(np.arctan(xi))*3600
    ty = np.rad2deg(np.arctan2(eta, np.sqrt(1+xi*xi)))*3600
    return lon, lat, tx, ty, np.hypot(dx, dy)/header['RSUN_OBS']


def project(lon, lat, header):
    b = np.deg2rad(lat)
    l = np.deg2rad(lon-header['CRLN_OBS'])
    B = np.deg2rad(header['CRLT_OBS'])
    R = header['RSUN_REF']
    X = R*np.cos(b)*np.sin(l)
    Y = R*(np.sin(b)*np.cos(B)-np.cos(b)*np.cos(l)*np.sin(B))
    Z = R*(np.sin(b)*np.sin(B)+np.cos(b)*np.cos(l)*np.cos(B))
    xi, eta = np.rad2deg([X/(header['DSUN_OBS']-Z), Y/(header['DSUN_OBS']-Z)])*3600
    a = np.deg2rad(header['CROTA2'])
    return (header['CRPIX1']-1+(xi*np.cos(a)+eta*np.sin(a))/header['CDELT1'],
            header['CRPIX2']-1+(-xi*np.sin(a)+eta*np.cos(a))/header['CDELT2'])


def find_fits(data, metadata):
    wanted = {row.sha256: (row.month, row.frame) for row in metadata.itertuples()}
    found = {}
    for path in sorted(Path(data).rglob('*')):
        if path.is_file() and path.name.lower().endswith(('.fits', '.fits.gz')):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in wanted:
                found[wanted[digest]] = path
            if len(found) == len(wanted):
                break
    missing = set(wanted.values()) - found.keys()
    if missing:
        raise ValueError(f'Missing FITS checksums for {sorted(missing)}')
    return found


def read_fits(path):
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdus:
        for hdu in hdus:
            if hdu.header.get('NAXIS') == 2 and hdu.header.get('NAXIS1') == 4096:
                return np.asarray(hdu.data, dtype=np.float32), dict(hdu.header)
    raise ValueError(f'No HMI image in {path}')


def verify_header(header, expected):
    if (header['QUALITY'] != 0 or header['CTYPE1'] != 'HPLN-TAN'
            or header['CTYPE2'] != 'HPLT-TAN' or header['CRVAL1'] != 0
            or header['CRVAL2'] != 0):
        raise ValueError('Unexpected HMI geometry or quality')
    for key in GEOMETRY_KEYS:
        if not np.isclose(header[key], expected[key], rtol=1e-14, atol=1e-8):
            raise ValueError(f'Metadata mismatch: {key}')
    if pd.Timestamp(header['DATE-OBS']) != pd.Timestamp(expected['date_obs']):
        raise ValueError('Observation time mismatch')
    if header['T_REC'] != expected['t_rec']:
        raise ValueError('Record time mismatch')


def fit_track(group):
    t = (group.frame.to_numpy()-7)/6
    lon = unwrap(group.lon.to_numpy())
    lat = group.lat.to_numpy()
    linear, quadratic = np.polyfit(t, lon, 1), np.polyfit(t, lon, 2)
    lat_fit = np.polyfit(t, lat, 1)
    pred, pred_lat = np.polyval(linear, t), np.polyval(lat_fit, t)
    residual = lon-pred
    return (dict(n=len(t), speed=linear[0]+CARRINGTON_RATE, rms=rms(residual),
                 acc=2*quadratic[0], lat_rate=lat_fit[0]), residual, pred, pred_lat)


def fit_polynomial(t, values, degree):
    coefficients = np.polyfit(t, values, degree)
    residual = values-np.polyval(coefficients, t)
    loo = np.array([values[i]-np.polyval(
        np.polyfit(np.delete(t, i), np.delete(values, i), degree), t[i])
        for i in range(len(t))])
    return coefficients, residual, rms(residual), rms(loo)


def peak_match(image, template):
    from skimage.feature import match_template

    corr = match_template(image, template)
    iy, ix = np.unravel_index(corr.argmax(), corr.shape)
    Y, X = np.indices(corr.shape)
    alternative = corr[(X-ix)**2+(Y-iy)**2 > 9].max()
    edge = iy in (0, corr.shape[0]-1) or ix in (0, corr.shape[1]-1)

    def offset(values):
        left, mid, right = map(float, values)
        denominator = left-2*mid+right
        return float(np.clip(.5*(left-right)/denominator, -.5, .5)) if denominator < 0 else 0.

    sx = 0. if edge else offset(corr[iy, ix-1:ix+2])
    sy = 0. if edge else offset(corr[iy-1:iy+2, ix])
    return ix+sx, iy+sy, float(corr[iy, ix]), float(corr[iy, ix]-alternative), edge
