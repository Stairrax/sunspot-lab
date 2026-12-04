import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, label, map_coordinates

from feb_mar_diagnostics import TABLES, CARRINGTON_RATE, sphere, fit_polynomial, peak_match

ARCHIVES = {
    '0bb5463f413388236db2221a72dc81777f5375079adde76fb488d2b903de1e82',
    'ae90075b786cd65313f2ec24a751d25a804af163ae63a1baff4029e5f48accd3',
}


def load_patches(paths, track):
    wanted = {(row.time_utc, row.candidate) for row in track.itertuples()}
    patches, candidates = {}, {}
    digests = {hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if digests != ARCHIVES:
        raise ValueError('Expected the original screen and dense review archives')
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            names = {name.replace(chr(92), '/'): name for name in archive.namelist()}
            for name in names:
                if 'mar15' not in name or not name.endswith('/candidates.csv'):
                    continue
                table = pd.read_csv(io.BytesIO(archive.read(names[name])))
                for row in table.itertuples():
                    key = (row.time_utc, row.candidate)
                    if key not in wanted:
                        continue
                    if key in patches:
                        raise ValueError(f'Duplicate candidate: {key}')
                    patch_name = name.rsplit('/', 1)[0]+f'/candidate_{row.candidate}_normalized.npy'
                    patches[key] = np.load(io.BytesIO(archive.read(names[patch_name])),
                                           allow_pickle=False).astype(float)
                    candidates[key] = row
    if patches.keys() != wanted:
        raise ValueError('Missing fixed candidate patches')
    return patches, candidates


def analyze(track, coordinates, metadata, patches, candidates):
    s = track.query("track == 'mar5'").sort_values('frame')
    m = coordinates.query("track == 'mar5'").sort_values('frame')
    if s.frame.tolist() != list(range(1, 14)) or s.frame.tolist() != m.frame.tolist():
        raise ValueError('Expected complete fixed March 5 track')
    meta = metadata.query('month == 3').set_index('frame')
    t = (m.frame.to_numpy()-7)/6
    lon = m.carrington_longitude_deg.to_numpy()
    models = [fit_polynomial(t, lon, degree) for degree in (1, 2, 3)]
    residual = models[0][1]
    measured = np.array([sphere(row.x_px, row.y_px, meta.loc[row.frame]) for row in s.itertuples()])
    if not np.allclose(measured, m[['carrington_longitude_deg', 'latitude_deg']], atol=1e-7, rtol=0):
        raise ValueError('Stored coordinates did not reproduce')

    rows = []
    for row in s.itertuples():
        a = patches[row.time_utc, row.candidate]
        lab, _ = label(a < .65)
        ids = np.flatnonzero(np.bincount(lab.ravel())[1:] >= 12)+1
        if len(ids) != 1:
            raise ValueError('Baseline mask is no longer isolated')
        mask = lab == ids[0]
        if mask.sum() != row.area_px or any((mask[0].any(), mask[-1].any(),
                                             mask[:, 0].any(), mask[:, -1].any())):
            raise ValueError('Baseline area or boundary mismatch')
        yy, xx = np.where(mask)
        weights = 1-a[mask]
        cx, cy = np.average(xx, weights=weights), np.average(yy, weights=weights)
        eig = np.linalg.eigvalsh(np.cov(np.stack([xx, yy]), bias=True))
        boundary = np.count_nonzero(mask & ~binary_erosion(mask))
        rows.append(dict(frame=row.frame, area=mask.sum(), mean_intensity=a[mask].mean(),
                         min_intensity=a[mask].min(), darkness_sum=weights.sum(),
                         axis_ratio=np.sqrt(eig[1]/eig[0]), boundary_fraction=boundary/mask.sum(),
                         center_offset_x=cx-xx.mean(), center_offset_y=cy-yy.mean(),
                         center_offset=np.hypot(cx-xx.mean(), cy-yy.mean()),
                         radius=m.loc[m.frame == row.frame, 'radius_fraction'].iloc[0],
                         latitude=m.loc[m.frame == row.frame, 'latitude_deg'].iloc[0]))
    morphology = pd.DataFrame(rows)
    morphology['residual_deg'] = residual
    morphology['area_mu_approx'] = morphology.area/np.sqrt(1-morphology.radius**2)
    for method in ('mask', 'ellipse'):
        lons = []
        for row in s.itertuples():
            seed = candidates[row.time_utc, row.candidate]
            lons.append(sphere(getattr(seed, method+'_x_px'), getattr(seed, method+'_y_px'),
                               meta.loc[row.frame])[0])
        morphology[method+'_lon_deg'] = lons
        morphology[method+'_residual_deg'] = fit_polynomial(t, np.asarray(lons), 1)[1]
    morphology['darkness_lon_deg'] = lon

    matches = []
    for size in (21, 31):
        half = size//2
        for refidx in (0, 6):
            ref = s.iloc[refidx]
            yy, xx = np.mgrid[-half:half+1, -half:half+1]
            template = map_coordinates(patches[ref.time_utc, ref.candidate],
                                       [yy+ref.y_px-ref.y0, xx+ref.x_px-ref.x0], order=1)
            block = []
            for row in s.itertuples():
                gate = 6
                yy, xx = np.mgrid[-half-gate:half+gate+1, -half-gate:half+gate+1]
                image = map_coordinates(patches[row.time_utc, row.candidate],
                                        [yy+row.y_px-row.y0, xx+row.x_px-row.x0], order=1)
                x, y, peak, margin, edge = peak_match(image, template)
                dx, dy = x-gate, y-gate
                longitude = sphere(row.x_px+dx, row.y_px+dy, meta.loc[row.frame])[0]
                block.append(dict(frame=row.frame, template_size=size, reference_frame=refidx+1,
                                  dx=dx, dy=dy, peak=peak, margin=margin, edge=edge,
                                  lon_deg=longitude))
            frame = pd.DataFrame(block)
            frame['linear_residual_deg'] = fit_polynomial(t, frame.lon_deg.to_numpy(), 1)[1]
            matches.append(frame)
    model_summary = pd.DataFrame([dict(degree=i, rms=result[2], loo_rms=result[3])
                                  for i, result in enumerate(models, 1)])
    return morphology, pd.concat(matches, ignore_index=True), model_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archives', type=Path, nargs=2)
    parser.add_argument('--tables', type=Path, default=TABLES)
    parser.add_argument('--output', type=Path, default=Path('results_mar5_diagnostic'))
    args = parser.parse_args()
    track = pd.read_csv(args.tables/'feb_mar_provisional_tracks.csv')
    coords = pd.read_csv(args.tables/'feb_mar_spherical_coordinates.csv')
    meta = pd.read_csv(args.tables/'feb_mar_fits_verified.csv')
    patches, candidates = load_patches(args.archives, track.query("track == 'mar5'"))
    morphology, matches, models = analyze(track, coords, meta, patches, candidates)
    args.output.mkdir(parents=True, exist_ok=False)
    morphology.to_csv(args.output/'mar5_morphology_diagnostic.csv', index=False)
    matches.to_csv(args.output/'mar5_template_diagnostic.csv', index=False)
    models.to_csv(args.output/'mar5_models.csv', index=False)
    print(models.to_string(index=False))


if __name__ == '__main__':
    main()
