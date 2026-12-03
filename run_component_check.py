import argparse
import csv
from pathlib import Path

import numpy as np

from component_centers import measure_component
from core import measure_centers


SEEDS = [(61,30),(23,28),(55,25),(49,24),(39,25),(26,25),(27,27)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patches', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results_component_check'))
    args = parser.parse_args()
    rows = []
    for number, seed in enumerate(SEEDS, 1):
        image = np.load(args.patches / f'frame_{number:02d}_patch.npy', allow_pickle=False)
        centers, area, info = measure_component(image, seed)
        try:
            old, _, _ = measure_centers(image)
            matched = all(np.allclose(centers[k],v,atol=1e-12,rtol=0) for k,v in old.items())
            old_status = 'accepted'
        except ValueError as error:
            matched = None
            old_status = str(error)
        rows.append(dict(frame=number, seed_x=seed[0], seed_y=seed[1], area_px=area,
                         old_status=old_status, matches_old=matched, neighbors=str(info['neighbor_areas_px']),
                         ellipse_status=info['ellipse_status'], darkness_x=centers['darkness'][0],
                         darkness_y=centers['darkness'][1]))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} selected-component measurements to {args.output}')


if __name__ == '__main__':
    main()
