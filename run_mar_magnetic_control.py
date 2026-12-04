import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label

from feb_mar_diagnostics import TABLES, GEOMETRY_KEYS, CARRINGTON_RATE, find_fits, read_fits, sphere, project, fit_polynomial

SIGNS = {"mar5": -1, "mar2": 1}
THRESHOLDS = (300, 500, 750, 1000)


def analyze(metadata, tracks, coordinates, magnetic_files, reader=read_fits):
    hmi = metadata.query("month == 3").set_index("frame")
    rows = []
    for frame in range(1, 14):
        data, h = reader(magnetic_files[3, frame])
        ref = hmi.loc[frame]
        if (data.shape != (4096, 4096) or h["QUALITY"] != 0
                or h["T_REC"] != ref.t_rec or h["CONTENT"] != "MAGNETOGRAM"
                or h["BUNIT"].lower() != "gauss" or h["CADENCE"] != 45):
            raise ValueError(f"Unexpected magnetic record {frame}")
        for key in GEOMETRY_KEYS:
            if h[key] != ref[key]:
                raise ValueError(f"Unexpected geometry difference: {frame}, {key}")
        for track, sign in SIGNS.items():
            seed = tracks[(tracks.track == track) & (tracks.frame == 1)].iloc[0]
            lon, lat = sphere(seed.x_px, seed.y_px, hmi.loc[1])
            px, py = project(lon, lat, h)
            ix, iy = round(px), round(py)
            z = data[iy-45:iy+46, ix-45:ix+46].astype(float)*sign
            yy, xx = np.indices(z.shape)
            xx, yy = xx+ix-45, yy+iy-45
            for threshold in THRESHOLDS:
                labels, n = label(np.isfinite(z) & (z >= threshold))
                candidates = []
                for k in range(1, n+1):
                    mask = labels == k
                    area = int(mask.sum())
                    if area < 12:
                        continue
                    flux = z[mask].sum()
                    x = np.average(xx[mask], weights=z[mask])
                    y = np.average(yy[mask], weights=z[mask])
                    if np.hypot(x-px, y-py) <= 25:
                        candidates.append((flux, k, area, x, y))
                candidates.sort(reverse=True)
                row = dict(track=track, frame=frame, threshold=threshold, pred_x=px,
                           pred_y=py, eligible=len(candidates))
                reason = "no_component"
                if candidates:
                    flux, k, area, x, y = candidates[0]
                    mask = labels == k
                    ratio = candidates[1][0]/flux if len(candidates) > 1 else 0
                    row.update(area=area, flux_G_px=flux, x=x, y=y, peak_G=float(z[mask].max()),
                               runner_up_ratio=ratio, offset_px=np.hypot(x-px, y-py))
                    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                        reason = "boundary"
                    elif ratio >= .5:
                        reason = "ambiguous"
                    else:
                        lon, lat = sphere(x, y, h)
                        mx, my = xx[mask].mean(), yy[mask].mean()
                        mlon, mlat = sphere(mx, my, h)
                        row.update(lon=lon, lat=lat, mask_x=mx, mask_y=my,
                                   mask_lon=mlon, mask_lat=mlat)
                        reason = "ok"
                row["status"] = reason
                rows.append(row)
    matches = pd.DataFrame(rows)
    return matches, summarize(matches, coordinates)


def summarize(matches, coordinates):
    summary = []
    for (track, threshold), g in matches.groupby(["track", "threshold"]):
        g = g[g.status == "ok"].sort_values("frame")
        if len(g) < 7 or g.frame.iloc[-1]-g.frame.iloc[0] < 6 or np.diff(g.frame).max() > 2:
            continue
        c = coordinates[(coordinates.track == track) & coordinates.frame.isin(g.frame)].sort_values("frame")
        if g.frame.tolist() != c.frame.tolist():
            raise ValueError("Missing paired continuum coordinates")
        t = (g.frame.to_numpy()-7)/6
        ic = c.carrington_longitude_deg.to_numpy()
        cr = fit_polynomial(t, ic, 1)
        for method, key in (("flux", "lon"), ("mask", "mask_lon")):
            mag = g[key].to_numpy()
            mr = fit_polynomial(t, mag, 1)
            y = mag-ic
            delta = fit_polynomial(t, y, 1)
            X = np.c_[np.ones(len(t)), t-t.mean()]
            e = y-X@np.linalg.lstsq(X, y, rcond=None)[0]
            scores = X*e[:, None]
            meat = scores.T@scores
            for j in range(len(t)):
                for k in range(j):
                    lag = int(g.frame.iloc[j]-g.frame.iloc[k])
                    if lag <= 2:
                        q = np.outer(scores[j], scores[k])
                        meat += (1-lag/3)*(q+q.T)
            bread = np.linalg.inv(X.T@X)
            hac = np.sqrt(max(0, (bread@meat@bread)[1, 1]*len(t)/(len(t)-2)))
            se = np.sqrt(np.sum(e**2)/(len(t)-2)/np.sum((t-t.mean())**2))
            summary.append(dict(track=track, threshold=threshold, method=method, n=len(t),
                                span_hours=(t[-1]-t[0])*24, max_gap_hours=np.diff(g.frame).max()*4,
                                mag_speed=mr[0][0]+CARRINGTON_RATE, ic_speed=cr[0][0]+CARRINGTON_RATE,
                                delta_speed=delta[0][0], delta_se_ols=se, mag_rms=mr[2], ic_rms=cr[2],
                                residual_corr=np.corrcoef(mr[1], cr[1])[0, 1], delta_rms=delta[2],
                                delta_se_hac2=hac))
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("hmi_magnetograms_mar"))
    parser.add_argument("--output", type=Path, default=Path("results_mar_magnetic"))
    args = parser.parse_args()
    metadata, tracks, coordinates = [pd.read_csv(TABLES/name) for name in (
        "feb_mar_fits_verified.csv", "feb_mar_provisional_tracks.csv", "feb_mar_spherical_coordinates.csv")]
    expected = pd.read_csv(TABLES.parent/"mar_magnetic"/"input_hashes.csv").assign(month=3)
    if expected.frame.tolist() != list(range(1, 14)):
        raise ValueError("Expected 13 fixed records")
    if expected.continuum_sha256.tolist() != metadata.query("month == 3").sort_values("frame").sha256.tolist():
        raise ValueError("Continuum provenance mismatch")
    files = find_fits(args.data, expected)
    matches, summary = analyze(metadata, tracks, coordinates, files)
    args.output.mkdir(parents=True, exist_ok=False)
    matches.to_csv(args.output/"matches.csv", index=False)
    summary.to_csv(args.output/"summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
