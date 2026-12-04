import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from feb_mar_diagnostics import TABLES, find_fits, verify_header, sphere
from run_feb_mar_replay import measure
from run_mar5_diagnostic import load_patches
from run_uncertainty_budget import regress


def blur_control(tracks, metadata, archives):
    rows = []
    h = metadata.query("month == 3").set_index("frame")
    for track in ("mar5", "mar2"):
        s = tracks.query("track == @track").sort_values("frame")
        patches, _ = load_patches(archives, s)
        for sigma in (0., .5, 1., 1.5):
            good, lons, baseline, shifts = [], [], [], []
            for r in s.itertuples():
                a = patches[r.time_utc, r.candidate]
                z = gaussian_filter(a, sigma) if sigma else a
                result, status = measure(z, .65)
                if result is None:
                    continue
                x, y = result[3]+r.x0, result[4]+r.y0
                good.append(r.frame)
                lons.append(sphere(x, y, h.loc[r.frame])[0])
                baseline.append(sphere(r.x_px, r.y_px, h.loc[r.frame])[0])
                shifts.append(np.hypot(x-r.x_px, y-r.y_px))
            t = (np.array(good)-1)/6
            valid = len(t) >= 7 and t[-1]-t[0] >= 1-1e-8 and np.diff(good).max() <= 2
            rows.append(dict(track=track, sigma_px=sigma, n=len(good),
                             frames=";".join(map(str, good)), time_pass=valid,
                             max_shift_px=max(shifts, default=np.nan),
                             speed=regress(t, lons)[0] if valid else np.nan,
                             paired_delta=regress(t, lons)[0]-regress(t, baseline)[0] if valid else np.nan))
    return pd.DataFrame(rows)


def telemetry_from_fits(metadata, data):
    from astropy.io import fits

    m = metadata.query("month == 3").sort_values("frame")
    paths = find_fits(data, m)
    rows = []
    for r in m.itertuples():
        with fits.open(paths[3, r.frame], memmap=False) as hdus:
            h = next(x.header for x in hdus if x.header.get("NAXIS1") == 4096
                     and x.header.get("NAXIS2") == 4096)
            verify_header(h, r._asdict())
            rows.append(dict(frame=r.frame, T_REC=h["T_REC"], OBS_VR=float(h["OBS_VR"]),
                             OBS_VW=float(h["OBS_VW"]), OBS_VN=float(h["OBS_VN"])))
    return pd.DataFrame(rows)


def orbital_control(coordinates, telemetry):
    rows = []
    for track in ("mar5", "mar2"):
        c = coordinates.query("track == @track").merge(telemetry, on="frame").sort_values("frame")
        if c.frame.tolist() != list(range(1, 14)):
            raise ValueError("Expected 13 common observations")
        t = (c.frame.to_numpy()-7)/6
        y = np.rad2deg(np.unwrap(np.deg2rad(c.carrington_longitude_deg.to_numpy())))
        v = c.OBS_VR.to_numpy()/1000
        models = [("linear", np.c_[np.ones(13), t]),
                  ("linear+vr", np.c_[np.ones(13), t, v]),
                  ("quadratic", np.c_[np.ones(13), t, t*t]),
                  ("quadratic+vr", np.c_[np.ones(13), t, t*t, v])]
        for name, X in models:
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            residual = y-X@coef
            loo = []
            for i in range(len(t)):
                keep = np.arange(len(t)) != i
                loo.append(y[i]-X[i]@np.linalg.lstsq(X[keep], y[keep], rcond=None)[0])
            rows.append(dict(track=track, model=name, speed=coef[1]+14.1844,
                             rms=np.sqrt(np.mean(residual**2)),
                             loo_rms=np.sqrt(np.mean(np.square(loo))),
                             vr_coef=coef[-1] if name.endswith("+vr") else np.nan))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path, nargs=2)
    parser.add_argument("--data", type=Path, default=Path("hmi_data"))
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results_mar_instrument"))
    args = parser.parse_args()
    tracks, metadata, coordinates = [pd.read_csv(TABLES/name) for name in (
        "feb_mar_provisional_tracks.csv", "feb_mar_fits_verified.csv",
        "feb_mar_spherical_coordinates.csv")]
    psf = blur_control(tracks, metadata, args.archives)
    telemetry = pd.read_csv(args.telemetry) if args.telemetry else telemetry_from_fits(metadata, args.data)
    orbital = orbital_control(coordinates, telemetry)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in (("psf_scenarios", psf), ("mar_orbital_telemetry", telemetry),
                        ("mar_orbital_control", orbital)):
        table.to_csv(args.output/(name+".csv"), index=False)


if __name__ == "__main__":
    main()
