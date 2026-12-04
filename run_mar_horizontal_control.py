import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from feb_mar_diagnostics import TABLES, GEOMETRY_KEYS, sphere, project, find_fits, read_fits
from run_mar_magnetic_projection import SIGNS, component, center, viewing_mu


def extremum(v, lo, hi, maximize):
    a, b = float(v.min()), float(v.max())
    for _ in range(50):
        c = (a+b)/2
        w = np.where((v > c) == maximize, hi, lo)
        if np.dot(w, v-c) > 0:
            a = c
        else:
            b = c
    return (a+b)/2


def analyze(metadata, tracks, paths, reader=read_fits):
    meta = metadata.query("month == 3").set_index("frame")
    rows = []
    for frame in range(1, 14):
        data, h = reader(paths[3, frame])
        ref = meta.loc[frame]
        if (data.shape != (4096, 4096) or h["QUALITY"] != 0
                or h["T_REC"] != ref.t_rec or h["CONTENT"] != "MAGNETOGRAM"
                or h["BUNIT"].lower() != "gauss" or h["CADENCE"] != 45):
            raise ValueError(f"Unexpected magnetic record {frame}")
        for key in GEOMETRY_KEYS:
            if h[key] != ref[key]:
                raise ValueError(f"Geometry mismatch {key}")
        for track, sign in SIGNS.items():
            seed = tracks.query("track == @track and frame == 1").iloc[0]
            px, py = project(*sphere(seed.x_px, seed.y_px, meta.loc[1]), h)
            ix, iy = round(px), round(py)
            yy, xx = np.mgrid[iy-45:iy+46, ix-45:ix+46]
            z = sign*data[iy-45:iy+46, ix-45:ix+46].astype(float)
            mask, status = component(z, xx, yy, px, py, 500)
            if status != "ok":
                raise ValueError(f"Missing baseline component: {track}, {frame}, {status}")
            origin = center(mask, z, xx, yy, h)["lon"]
            mu = viewing_mu(xx[mask], yy[mask], h)
            v = (sphere(xx[mask], yy[mask], h)[0]-origin+180)%360-180
            signal = z[mask]
            base = np.average(v, weights=signal/mu**2)+origin
            for k in (0., .1, .3, .5):
                q = k*np.sqrt(1-mu**2)
                if np.any(mu <= q):
                    raise ValueError("Field ratio does not imply positive finite radial weights")
                lo, hi = signal/(mu+q)/mu, signal/(mu-q)/mu
                lower = extremum(v, lo, hi, False)+origin
                upper = extremum(v, lo, hi, True)+origin
                if not lower-1e-10 <= base <= upper+1e-10:
                    raise ValueError("Baseline lies outside envelope")
                rows.append(dict(track=track, frame=frame, k=k, mu_min=mu.min(),
                                 area=int(mask.sum()), base_lon=base,
                                 lower_lon=lower, upper_lon=upper))
        del data
    return pd.DataFrame(rows)


def summarize(rows):
    results = []
    for (track, k), g in rows.groupby(["track", "k"]):
        g = g.sort_values("frame")
        if g.frame.tolist() != list(range(1, 14)):
            raise ValueError("Expected complete fixed time series")
        t = (g.frame.to_numpy()-7)/6
        w = t/(t@t)
        a = g.lower_lon.to_numpy()-g.base_lon.to_numpy()
        b = g.upper_lon.to_numpy()-g.base_lon.to_numpy()
        results.append(dict(track=track, k=k, base_speed=14.1844+w@g.base_lon,
                            lower_delta=np.minimum(w*a, w*b).sum(),
                            upper_delta=np.maximum(w*a, w*b).sum(),
                            min_mu=g.mu_min.min()))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("hmi_magnetograms_mar"))
    parser.add_argument("--output", type=Path, default=Path("results_magnetic_horizontal"))
    args = parser.parse_args()
    metadata = pd.read_csv(TABLES/"feb_mar_fits_verified.csv")
    tracks = pd.read_csv(TABLES/"feb_mar_provisional_tracks.csv")
    expected = pd.read_csv(TABLES.parent/"mar_magnetic"/"input_hashes.csv").assign(month=3)
    if expected.frame.tolist() != list(range(1, 14)):
        raise ValueError("Expected 13 fixed records")
    if expected.continuum_sha256.tolist() != metadata.query("month == 3").sort_values("frame").sha256.tolist():
        raise ValueError("Continuum provenance mismatch")
    paths = find_fits(args.data, expected)
    rows = analyze(metadata, tracks, paths)
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    rows.to_csv(args.output/"bounds.csv", index=False)
    summary.to_csv(args.output/"summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
