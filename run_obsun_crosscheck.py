import argparse
import csv
import hashlib
import json
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
from astropy.coordinates import SkyCoord, angular_separation
from astropy.time import Time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as PlotPath
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label
from sunpy.coordinates import frames
import sunpy.map

from feb_mar_diagnostics import TABLES, project as manual_project, verify_header
from run_hmi_pilot import normalize_disk


DATES = ('2023-03-15', '2023-03-16', '2023-03-17')
TRACKS = ('mar5', 'mar2')
SLOT = '09'
THRESHOLD = 0.90
HALF_WIDTH = 75


def station_data(day, archive_dir):
    url = f'https://obsun.ru/{day}_{SLOT}'
    path = archive_dir / f'{day}.html'
    if path.is_file():
        page = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=20) as response:
            page = response.read()
    match = re.search(rb'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    if match is None:
        raise ValueError(f'No map data at {url}')
    groups = [g for g in json.loads(match.group(1))['objectGroups'] if g['objectType'] == 'SSKMAS']
    if len(groups) != 1:
        raise ValueError(f'Expected one Kislovodsk spot layer for {day}')
    station = groups[0]
    timestamp = datetime.strptime(station['observationTime'], '%Y.%m.%d %H:%M:%S UTC')
    if timestamp.date().isoformat() != day or station['areaUnit'].strip() != '&mu;sh':
        raise ValueError(f'Unexpected observation date or area unit for {day}')
    if not path.exists():
        archive_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(page)
    return station, Time(timestamp, scale='utc'), url, hashlib.sha256(page).hexdigest()


def read_verified_map(source, row):
    record = row['t_rec'].replace('_TAI', '').replace(':', '_')
    filename = f'hmi.ic_45s.{record}_TAI.continuum.fits'
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            names = [name for name in archive.namelist() if name.replace('\\', '/').rsplit('/', 1)[-1] == filename]
            if len(names) != 1:
                raise ValueError(f'Expected one {filename}, found {len(names)} in {source}')
            raw = archive.read(names[0])
    else:
        paths = sorted(source.rglob(filename))
        if len(paths) != 1:
            raise ValueError(f'Expected one {filename}, found {len(paths)} under {source}')
        raw = paths[0].read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError(f'Unexpected checksum for {filename}')
    with TemporaryDirectory() as work:
        path = Path(work) / filename
        path.write_bytes(raw)
        solar_map = sunpy.map.Map(str(path))
    header = {str(key).upper(): value for key, value in solar_map.meta.items()}
    verify_header(header, row)
    if 'continuum' not in header.get('CONTENT', '').lower():
        raise ValueError(f'Expected a continuum image in {filename}')
    return solar_map, filename


def degrees_between(lon, lat, obj):
    separation = angular_separation(lon * u.deg, lat * u.deg, obj['avgLon'] * u.deg, obj['avgLat'] * u.deg)
    return float(separation.to_value(u.deg))


def select_spot(objects, lon, lat):
    candidates = sorted((degrees_between(lon, lat, obj), obj['objectID'], obj)
                        for obj in objects if obj['isUmbra'] is False)
    if not candidates or candidates[0][0] > 0.35:
        raise ValueError('No station spot within 0.35 deg')
    separation, identifier, spot = candidates[0]
    runner_up = candidates[1][0] if len(candidates) > 1 else None
    if runner_up is not None and runner_up - separation < 0.20:
        raise ValueError('Ambiguous nearest station spot')
    umbrae = [obj for obj in objects if obj['isUmbra'] is True and obj['groupNumber'] == spot['groupNumber']
              and obj['objectID'].startswith(identifier + '-')]
    return spot, umbrae, separation, runner_up


def project(points, solar_map):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError('Invalid longitude/latitude coordinates')
    if np.any(np.abs(points[:, 1]) > 90):
        raise ValueError('Latitude outside solar sphere')
    frame = frames.HeliographicCarrington(obstime=solar_map.reference_date, observer=solar_map.observer_coordinate,
                                           rsun=solar_map.rsun_meters)
    coordinates = SkyCoord(points[:, 0] * u.deg, points[:, 1] * u.deg, frame=frame)
    projected = coordinates.transform_to(solar_map.coordinate_frame)
    if not np.all(projected.is_visible()):
        raise ValueError('Station coordinates are on the far side')
    east, north = solar_map.world_to_pixel(projected)
    xy = np.column_stack((east.value, north.value))
    if not np.isfinite(xy).all():
        raise ValueError('Invalid WCS projection')
    return xy


def rings(obj, solar_map):
    contours = [obj['contour'], *(hole['contour'] for hole in obj.get('holes', []))]
    return [project(ring, solar_map) for ring in contours]


def rasterize(contours, x0, y0, shape):
    y, x = np.indices(shape)
    centers = np.column_stack((x.ravel() + x0, y.ravel() + y0))
    masks = []
    for ring in contours:
        if len(ring) < 3:
            raise ValueError('Contour has fewer than three vertices')
        path = PlotPath(np.vstack((ring, ring[0])), closed=True)
        masks.append(path.contains_points(centers).reshape(shape))
    return masks[0] & ~np.logical_or.reduce(masks[1:]) if len(masks) > 1 else masks[0]


def threshold_mask(patch, seed):
    labels, _ = label(gaussian_filter(patch, sigma=1) < THRESHOLD)
    x, y = seed
    selected = labels[y, x]
    if selected == 0:
        return None, 'seed_outside_threshold'
    mask = labels == selected
    if np.any(mask[[0, -1], :]) or np.any(mask[:, [0, -1]]):
        return None, 'threshold_reaches_edge'
    return mask, 'visual_review'


def plot_rings(ax, contours, color, label_text=None):
    for index, ring in enumerate(contours):
        closed = np.vstack((ring, ring[0]))
        ax.plot(*closed.T, color=color, linewidth=1.1, label=label_text if index == 0 else None)


def compare(solar_map, normalized, spot, umbrae, track, ax):
    sx, sy = round(float(track['x_px'])), round(float(track['y_px']))
    x0, y0 = sx - HALF_WIDTH, sy - HALF_WIDTH
    x1, y1 = sx + HALF_WIDTH + 1, sy + HALF_WIDTH + 1
    patch = normalized[y0:y1, x0:x1]
    if patch.shape != (2 * HALF_WIDTH + 1,) * 2 or not np.isfinite(patch).all():
        raise ValueError('Image cutout is incomplete or invalid')
    full = rings(spot, solar_map)
    for ring in full:
        if np.any((ring <= [x0, y0]) | (ring >= [x1 - 1, y1 - 1])):
            raise ValueError('Station contour touches the crop edge')
    station_mask = rasterize(full, x0, y0, patch.shape)
    station_x, station_y = project([[spot['avgLon'], spot['avgLat']]], solar_map)[0]
    offset = np.hypot(station_x - float(track['x_px']), station_y - float(track['y_px']))
    header = {str(key).upper(): value for key, value in solar_map.meta.items()}
    check_x, check_y = manual_project(spot['avgLon'], spot['avgLat'], header)
    mask, status = threshold_mask(patch, (sx - x0, sy - y0))
    ax.imshow(patch, origin='lower', cmap='gray', vmin=0.25, vmax=1.08,
              extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5))
    plot_rings(ax, full, '#00e5ff', 'ObsUn external contour')
    for index, umbra in enumerate(umbrae):
        plot_rings(ax, rings(umbra, solar_map), '#ffe45b', 'ObsUn umbra' if index == 0 else None)
    if mask is not None:
        ax.contour(np.arange(x0, x1), np.arange(y0, y1), mask, levels=[0.5], colors='#ff6cbd', linewidths=1)
    ax.plot(float(track['x_px']), float(track['y_px']), '+', color='white', markersize=6)
    ax.set(xlabel='HMI x (px)', ylabel='HMI y (px)')
    result = {'threshold_status': status, 'station_projected_px': int(station_mask.sum()),
              'station_center_offset_px': float(offset), 'hmi_center_inside_station': bool(station_mask[sy - y0, sx - x0]), 'projection_check_px': float(np.hypot(check_x - station_x, check_y - station_y)),
              'hmi_threshold_px': '', 'iou_diagnostic': ''}
    if mask is not None and station_mask.any():
        result.update(hmi_threshold_px=int(mask.sum()),
                      iou_diagnostic=float((mask & station_mask).sum() / (mask | station_mask).sum()))
    return result


def run(source, cache, out):
    verified = pd.read_csv(TABLES / 'feb_mar_fits_verified.csv')
    verified = verified.loc[verified['month'] == 3].to_dict('records')
    tracks = pd.read_csv(TABLES / 'feb_mar_provisional_tracks.csv').to_dict('records')
    coordinates = pd.read_csv(TABLES / 'feb_mar_spherical_coordinates.csv').to_dict('records')
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    fig, axes = plt.subplots(len(DATES), len(TRACKS), figsize=(10, 13), squeeze=False)
    for day, panels in zip(DATES, axes):
        station, observed, url, page_sha = station_data(day, cache)
        row = min(verified, key=lambda item: abs((Time(item['date_obs'], scale='utc') - observed).sec))
        solar_map, filename = read_verified_map(source, row)
        hmi_time = Time(row['date_obs'], scale='utc')
        dt = float((hmi_time - observed).to_value(u.min))
        center = solar_map.world_to_pixel(SkyCoord(0 * u.arcsec, 0 * u.arcsec, frame=solar_map.coordinate_frame))
        rx = solar_map.rsun_obs.to_value(u.arcsec) / abs(solar_map.scale.axis1.to_value(u.arcsec / u.pix))
        ry = solar_map.rsun_obs.to_value(u.arcsec) / abs(solar_map.scale.axis2.to_value(u.arcsec / u.pix))
        normalized, _, _, _ = normalize_disk(np.asarray(solar_map.data, dtype=np.float32), center.x.value, center.y.value, rx, ry)
        for track_name, ax in zip(TRACKS, panels):
            track = next(item for item in tracks if item['track'] == track_name and item['frame'] == row['frame'])
            coord = next(item for item in coordinates if item['track'] == track_name and item['frame'] == row['frame'])
            result = {'track': track_name, 'station_utc': observed.isot, 'hmi_utc': hmi_time.isot,
                      'hmi_minus_station_min': round(dt, 2), 'station_instrument': station['instrument'],
                      'independent_instrument': station['instrument'] == 'Photoheliograph', 'source_url': url, 'source_page_sha256': page_sha, 'hmi_file': filename, 'hmi_sha256': row['sha256'],
                      'status': 'asynchronous_diagnostic' if abs(dt) > 30 else 'visual_review'}
            try:
                spot, umbrae, separation, runner_up = select_spot(station['objects'], coord['carrington_longitude_deg'], coord['latitude_deg'])
                result.update(spot_id=spot['objectID'], station_area_msh=spot['area'],
                              station_umbra_msh=sum(obj['area'] for obj in umbrae) if umbrae else '',
                              station_umbra_count=len(umbrae), center_separation_deg=separation, runner_up_deg=runner_up)
                result.update(compare(solar_map, normalized, spot, umbrae, track, ax))
                ax.set_title(f'{day} · {track_name} / {spot["objectID"]}\n{station["instrument"]} · Δt={dt:+.0f} min')
            except ValueError as error:
                result.update(status='rejected', reason=str(error))
                ax.set(title=f'{day} / {track_name}: rejected')
                ax.axis('off')
            rows.append(result)
    fig.suptitle('ObsUn / HMI diagnostic • cyan: external contour • yellow: umbra\nPink: HMI threshold 0.90 • white: HMI tracked center • no image registration')
    fig.tight_layout()
    fig.savefig(out / 'overlays.png', dpi=140)
    plt.close(fig)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / 'matches.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(out.resolve())


def main():
    parser = argparse.ArgumentParser(description='Build ObsUn / HMI overlays for the documented March pilot')
    parser.add_argument('--data', type=Path, default=Path('hmi_data'), help='FITS directory or feb_mar_fits.zip')
    parser.add_argument('--cache', type=Path, default=Path('results_obsun_cache'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    out = args.output or Path('results_obsun_crosscheck') / datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    if not args.data.exists():
        parser.error(f'Missing FITS directory or archive: {args.data}')
    run(args.data, args.cache, out)


if __name__ == '__main__':
    main()
