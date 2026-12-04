import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from feb_mar_diagnostics import (TABLES, find_fits, read_fits, verify_header,
                                 sphere, project, peak_match, fit_track, rms)


def track_neighbors(metadata, seeds, files, reader=read_fits):
    meta = metadata.query('month == 3').set_index('frame')
    if sorted(seeds.candidate) != [2, 4, 5, 11, 12, 13, 17]:
        raise ValueError('Unexpected initial candidates')
    sizes, gate = (21, 31, 51), 35
    initial, hdr = reader(files[3, 1])
    verify_header(hdr, meta.loc[1])
    templates, positions = {}, {}
    for row in seeds.itertuples():
        x, y = row.darkness_x_px, row.darkness_y_px
        positions[row.candidate] = sphere(x, y, meta.loc[1])
        for size in sizes:
            q = np.arange(size)-size//2
            yy, xx = np.meshgrid(y+q, x+q, indexing='ij')
            templates[row.candidate, size] = map_coordinates(initial, [yy, xx], order=1)
    rows = []
    for frame in range(1, 14):
        image, header = (initial, hdr) if frame == 1 else reader(files[3, frame])
        h = meta.loc[frame]
        verify_header(header, h)
        for candidate, position in positions.items():
            px, py = project(*position, h)
            ix, iy = round(px), round(py)
            for size in sizes:
                radius = size//2+gate
                patch = image[iy-radius:iy+radius+1, ix-radius:ix+radius+1]
                if patch.shape != (2*radius+1,)*2 or not np.isfinite(patch).all():
                    raise ValueError(f'Invalid search patch: {frame}, {candidate}, {size}')
                dx, dy, peak, margin, edge = peak_match(patch, templates[candidate, size])
                x, y = ix-gate+dx, iy-gate+dy
                lon, lat = sphere(x, y, h)
                rows.append(dict(candidate=candidate, template=size, frame=frame, x=x, y=y,
                                 pred_x=px, pred_y=py, corr=peak, margin=margin, edge=edge,
                                 accepted=not edge and peak >= .70 and margin >= .05,
                                 lon=lon, lat=lat))
    return pd.DataFrame(rows)


def summarize(metadata, matches):
    meta = metadata.query('month == 3').set_index('frame')
    summary, residuals, paired, translations = [], [], [], []

    def pixel_residual(group, lon, lat):
        pred = np.array([project(ll, bb, meta.loc[i])
                         for ll, bb, i in zip(lon, lat, group.frame)])
        return group[['x', 'y']].to_numpy()-pred

    for size in (21, 31):
        groups = {}
        for candidate in (5, 4, 2):
            g = matches[(matches.candidate == candidate) & (matches.template == size)
                        & matches.accepted].sort_values('frame')
            groups[candidate] = g
            result, res, lon, lat = fit_track(g)
            summary.append(dict(candidate=candidate, template=size, **result))
            pix = pixel_residual(g, lon, lat)
            for frame, r, (dx, dy) in zip(g.frame, res, pix):
                residuals.append(dict(candidate=candidate, template=size, frame=frame,
                                      res_lon_deg=r, res_x_px=dx, res_y_px=dy))
        for candidate in (4, 2):
            common = np.intersect1d(groups[5].frame, groups[candidate].frame)
            a = groups[5][groups[5].frame.isin(common)]
            b = groups[candidate][groups[candidate].frame.isin(common)]
            ra, rb = fit_track(a)[1], fit_track(b)[1]
            paired.append(dict(candidate=candidate, template=size, n=len(common),
                               correlation=np.corrcoef(ra, rb)[0, 1], rms_difference=rms(ra-rb)))
        pix = {}
        for candidate, g in groups.items():
            g = g[g.frame <= 12]
            if g.frame.tolist() != list(range(1, 13)):
                raise ValueError('Expected 12 common frames')
            _, _, lon, lat = fit_track(g)
            pix[candidate] = pixel_residual(g, lon, lat)
        correction = (pix[4]+pix[2])/2
        before = np.sqrt(np.mean(pix[5]**2, axis=0))
        after = np.sqrt(np.mean((pix[5]-correction)**2, axis=0))
        translations.append(dict(template=size, x_before=before[0], y_before=before[1],
                                 x_after=after[0], y_after=after[1]))
    return tuple(pd.DataFrame(rows) for rows in (summary, residuals, paired, translations))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('hmi_data'))
    parser.add_argument('--tables', type=Path, default=TABLES)
    parser.add_argument('--output', type=Path, default=Path('results_mar_neighbor'))
    args = parser.parse_args()
    metadata = pd.read_csv(args.tables/'feb_mar_fits_verified.csv')
    seeds = pd.read_csv(args.tables/'mar_initial_seeds.csv')
    files = find_fits(args.data, metadata.query('month == 3'))
    matches = track_neighbors(metadata, seeds, files)
    summary, residuals, paired, translations = summarize(metadata, matches)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in [('matches', matches), ('summary', summary), ('residuals', residuals),
                        ('paired', paired), ('translation', translations)]:
        table.to_csv(args.output/f'mar_neighbor_{name}.csv', index=False)
    print(summary.to_string(index=False))
    print(translations.to_string(index=False))


if __name__ == '__main__':
    main()
