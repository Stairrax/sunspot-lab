import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, gaussian_filter1d, label, map_coordinates

from feb_mar_diagnostics import TABLES, CARRINGTON_RATE, sphere, find_fits, read_fits, verify_header, fit_polynomial
from run_mar5_diagnostic import load_patches

TRACKS = ("feb49", "feb57", "mar5", "mar2")
SIGMAS = (.5, .75, 1., 1.5)


def regress(t, y):
    y = np.rad2deg(np.unwrap(np.deg2rad(y)))
    b = np.polyfit(t, y, 1)
    e = y - np.polyval(b, t)
    return b[0] + CARRINGTON_RATE, float(np.sqrt(np.mean(e**2)))


def limb_fit(data, h, sigma):
    a = np.linspace(0, 2*np.pi, 720, endpoint=False)
    dr = np.arange(-8, 8.01, .25)
    cx, cy = h["CRPIX1"]-1, h["CRPIX2"]-1
    rx = h["RSUN_OBS"]/abs(h["CDELT1"])
    ry = h["RSUN_OBS"]/abs(h["CDELT2"])
    xx = cx + np.cos(a[:, None])*(rx+dr)
    yy = cy + np.sin(a[:, None])*(ry+dr)
    vals = map_coordinates(data, [yy, xx], order=1, mode="constant", cval=np.nan)
    g = -np.gradient(gaussian_filter1d(vals, sigma/.25, axis=1), .25, axis=1)
    g[:, (dr < -4) | (dr > 4)] = -np.inf
    ids = np.argmax(np.where(np.isfinite(g), g, -np.inf), axis=1)
    good = np.isfinite(vals).all(axis=1) & (ids > 16) & (ids < 48)
    ij = np.arange(len(a))
    i = np.clip(ids, 1, len(dr)-2)
    left, mid, right = g[ij, i-1], g[ij, i], g[ij, i+1]
    good &= np.isfinite(left) & np.isfinite(mid) & np.isfinite(right) & (mid > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = np.clip(.5*(left-right)/(left-2*mid+right), -.5, .5)
    y = dr[i]+.25*delta
    good &= np.isfinite(y)
    X = np.stack([np.ones(len(a)), np.cos(a), np.sin(a), np.cos(2*a), np.sin(2*a)], axis=1)
    for _ in range(4):
        b = np.linalg.lstsq(X[good], y[good], rcond=None)[0]
        e = y-X@b
        median = np.median(e[good])
        mad = 1.4826*np.median(np.abs(e[good]-median))
        good &= np.abs(e-median) < max(3*mad, .15)
    if good.sum() < 360:
        raise ValueError("Insufficient valid limb samples")
    b = np.linalg.lstsq(X[good], y[good], rcond=None)[0]
    e = y-X@b
    return dict(radius_offset=b[0], dx=b[1], dy=b[2], cos2=b[3], sin2=b[4],
                n=int(good.sum()), rms=np.sqrt(np.mean(e[good]**2)))


def limb_control(metadata, tracks, files, reader=read_fits):
    h = metadata.query("month == 3").set_index("frame")
    rows = []
    for frame in range(1, 14):
        image, header = reader(files[3, frame])
        verify_header(header, h.loc[frame])
        for sigma in SIGMAS:
            rows.append(dict(frame=frame, sigma=sigma, **limb_fit(image, header, sigma)))
        del image
    limbs = pd.DataFrame(rows)
    effects = []
    for sigma, group in limbs.groupby("sigma"):
        group = group.set_index("frame")
        for track in ("mar5", "mar2"):
            s = tracks.query("track == @track").sort_values("frame")
            values = [[], [], []]
            for r in s.itertuples():
                header = h.loc[r.frame].to_dict()
                l = group.loc[r.frame]
                values[0].append(sphere(r.x_px, r.y_px, header)[0])
                header["CRPIX1"] += l.dx
                header["CRPIX2"] += l.dy
                values[1].append(sphere(r.x_px, r.y_px, header)[0])
                for key in ("CDELT1", "CDELT2"):
                    header[key] *= header["RSUN_OBS"]/(header["RSUN_OBS"]+l.radius_offset*abs(header[key]))
                values[2].append(sphere(r.x_px, r.y_px, header)[0])
            base, center, both = [regress((s.frame.to_numpy()-7)/6, y) for y in values]
            effects.append(dict(sigma=sigma, track=track, speed_base=base[0],
                                delta_center=center[0]-base[0], delta_center_scale=both[0]-base[0],
                                rms_before=base[1], rms_center=center[1], rms_center_scale=both[1]))
    return limbs, pd.DataFrame(effects)


def geometric_scenarios(metadata, tracks, summary):
    h = metadata.set_index(["month", "frame"])
    result = []
    for track in TRACKS:
        s = tracks.query("track == @track").sort_values("frame")
        headers = [h.loc[r.month, r.frame].to_dict() for r in s.itertuples()]
        xy = list(zip(s.x_px, s.y_px))
        t = (s.frame.to_numpy()-7)/6
        centered = t-t.mean()
        weights = centered/(centered@centered)

        def rate(headers, xy=xy):
            return regress(t, [sphere(x, y, m)[0] for (x, y), m in zip(xy, headers)])[0]

        base = rate(headers)
        dx, dy = [], []
        for (x, y), m in zip(xy, headers):
            dx.append((sphere(x+.001, y, m)[0]-sphere(x-.001, y, m)[0])/.002)
            dy.append((sphere(x, y+.001, m)[0]-sphere(x, y-.001, m)[0])/.002)
        g = np.hypot(dx, dy)
        sel = summary[(summary.track == track) & summary.time_pass]
        ref = sel[(sel.threshold == .65) & (sel.method == "darkness")].iloc[0]
        row = dict(track=track, speed=base, se_ols=ref.se, se_hac=ref.hac2,
                   loo_max=max(abs(base-ref.loo_min), abs(base-ref.loo_max)),
                   paired_method_max=sel.paired_delta.abs().max(),
                   position_sigma_scenario=.1*np.linalg.norm(weights*g),
                   position_bound_scenario=.1*np.sum(np.abs(weights)*g),
                   roll_003=rate([dict(m, CROTA2=m["CROTA2"]+.003) for m in headers])-base,
                   scale_1e4=rate([dict(m, CDELT1=m["CDELT1"]*1.0001,
                                       CDELT2=m["CDELT2"]*1.0001) for m in headers])-base)
        for depth in (100, 400, 600, 1000):
            row[f"depth_{depth}_km"] = rate([dict(m, RSUN_REF=m["RSUN_REF"]-1000*depth)
                                             for m in headers])-base
        result.append(row)
    return pd.DataFrame(result)


def periodic_control(coordinates):
    rows = []
    for track in TRACKS:
        s = coordinates.query("track == @track").sort_values("frame")
        t = (s.frame.to_numpy()-7)/6
        y = np.rad2deg(np.unwrap(np.deg2rad(s.carrington_longitude_deg.to_numpy())))
        one = np.ones_like(t)
        daily = [np.sin(2*np.pi*t), np.cos(2*np.pi*t)]
        halfday = [np.sin(4*np.pi*t), np.cos(4*np.pi*t)]
        models = {"linear": [one, t], "quadratic": [one, t, t*t],
                  "daily": [one, t]+daily, "halfday": [one, t]+halfday,
                  "daily+halfday": [one, t]+daily+halfday}
        for name, columns in models.items():
            X = np.column_stack(columns)
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            e = y-X@b
            loo = []
            for i in range(len(t)):
                keep = np.arange(len(t)) != i
                loo.append(y[i]-X[i]@np.linalg.lstsq(X[keep], y[keep], rcond=None)[0])
            rows.append(dict(track=track, model=name, rms=np.sqrt(np.mean(e**2)),
                             loo=np.sqrt(np.mean(np.square(loo))), speed=b[1]+CARRINGTON_RATE,
                             amplitude=np.hypot(b[2], b[3]) if name in ("daily", "halfday") else np.nan))
    return pd.DataFrame(rows)


def morphology_control(tracks, coordinates, metadata, archives, matches):
    s = tracks.query("track == 'mar2'").sort_values("frame")
    c = coordinates.query("track == 'mar2'").sort_values("frame").set_index("frame")
    h = metadata.query("month == 3").set_index("frame")
    patches, candidates = load_patches(archives, s)
    rows = []
    for r in s.itertuples():
        a = patches[r.time_utc, r.candidate]
        labs, _ = label(a < .65)
        ids = np.flatnonzero(np.bincount(labs.ravel())[1:] >= 12)+1
        if len(ids) != 1:
            raise ValueError("Mask is not isolated")
        mask = labs == ids[0]
        if mask.sum() != r.area_px:
            raise ValueError("Mask area mismatch")
        y, x = np.where(mask)
        w = 1-a[mask]
        cx, cy = np.average(x, weights=w), np.average(y, weights=w)
        eig = np.linalg.eigvalsh(np.cov(np.stack([x, y]), bias=True))
        q = c.loc[r.frame]
        seed = candidates[r.time_utc, r.candidate]
        row = dict(frame=r.frame, area=int(mask.sum()), mean_intensity=a[mask].mean(),
                   min_intensity=a[mask].min(), darkness_sum=w.sum(),
                   axis_ratio=np.sqrt(eig[1]/eig[0]),
                   boundary_fraction=np.count_nonzero(mask & ~binary_erosion(mask))/mask.sum(),
                   center_offset=np.hypot(cx-x.mean(), cy-y.mean()), radius=q.radius_fraction,
                   latitude=q.latitude_deg, area_mu_approx=mask.sum()/np.sqrt(1-q.radius_fraction**2),
                   darkness_lon_deg=q.carrington_longitude_deg, residual_deg=q.residual_deg)
        for method in ("mask", "ellipse"):
            row[method+"_lon_deg"] = sphere(getattr(seed, method+"_x_px"),
                                           getattr(seed, method+"_y_px"), h.loc[r.frame])[0]
        rows.append(row)
    morph = pd.DataFrame(rows)
    t = (morph.frame.to_numpy()-7)/6
    models = []
    for field in ("mean_intensity", "min_intensity", "darkness_sum", "axis_ratio",
                  "boundary_fraction", "center_offset", "radius", "area_mu_approx"):
        detrended = fit_polynomial(t, morph[field].to_numpy(), 1)[1]
        models.append(dict(field=field, correlation=np.corrcoef(detrended, morph.residual_deg)[0, 1]))
    windows = []
    for n in range(7, 14):
        speed, rms = regress(t[:n], morph.darkness_lon_deg.iloc[:n])
        windows.append(dict(n=n, hours=4*(n-1), speed=speed, rms=rms))
    pairs = []
    for size in (21, 31, 51):
        m = matches[(matches.candidate == 2) & (matches.template == size) & matches.accepted].sort_values("frame")
        t = (m.frame.to_numpy()-7)/6
        a, b = regress(t, m.lon)[0], regress(t, c.loc[m.frame, "carrington_longitude_deg"])[0]
        pairs.append(dict(template=size, n=len(m), template_speed=a, darkness_speed=b, delta=a-b))
    return morph, pd.DataFrame(models), pd.DataFrame(windows), pd.DataFrame(pairs)


def intensity_noise_control(tracks, metadata, archives, repetitions=200):
    from run_feb_mar_replay import measure

    rng = np.random.default_rng(20261205)
    rows = []
    h = metadata.query("month == 3").set_index("frame")
    for track in ("mar5", "mar2"):
        s = tracks.query("track == @track").sort_values("frame")
        patches, _ = load_patches(archives, s)
        t = (s.frame.to_numpy()-7)/6
        items = [(patches[r.time_utc, r.candidate], r.x0, r.y0, h.loc[r.frame].to_dict(), r.x_px, r.y_px)
                 for r in s.itertuples()]
        base = np.array([sphere(x, y, header)[0] for _, _, _, header, x, y in items])
        for sigma in (.0003, .003):
            deltas, full, fails = [], 0, 0
            for _ in range(repetitions):
                good, lons = [], []
                for j, (a, x0, y0, header, _, _) in enumerate(items):
                    result, status = measure(a+rng.normal(0, sigma, a.shape), .65)
                    if result is None:
                        fails += 1
                        continue
                    good.append(j)
                    lons.append(sphere(result[3]+x0, result[4]+y0, header)[0])
                good = np.asarray(good, dtype=int)
                if len(good) < 7 or t[good[-1]]-t[good[0]] < 1-1e-8 or np.diff(good).max() > 2:
                    continue
                deltas.append(regress(t[good], lons)[0]-regress(t[good], base[good])[0])
                full += len(good) == 13
            rows.append(dict(track=track, sigma_norm=sigma, replicates=repetitions,
                             valid=len(deltas), full=full, frame_rejects=fails,
                             mean_delta=np.mean(deltas), sd_delta=np.std(deltas, ddof=1),
                             q025=np.quantile(deltas, .025), q975=np.quantile(deltas, .975)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path, nargs=2)
    parser.add_argument("--data", type=Path, default=Path("hmi_data"))
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--output", type=Path, default=Path("results_uncertainty_budget"))
    args = parser.parse_args()
    metadata, tracks, summary, coordinates, matches = [pd.read_csv(args.tables/name) for name in (
        "feb_mar_fits_verified.csv", "feb_mar_provisional_tracks.csv", "feb_mar_spherical_summary.csv",
        "feb_mar_spherical_coordinates.csv", "mar_neighbor_matches.csv")]
    files = find_fits(args.data, metadata.query("month == 3"))
    limbs, effects = limb_control(metadata, tracks, files)
    scenarios = geometric_scenarios(metadata, tracks, summary)
    periodic = periodic_control(coordinates)
    morph, correlations, windows, pairs = morphology_control(tracks, coordinates, metadata, args.archives, matches)
    noise = intensity_noise_control(tracks, metadata, args.archives)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in zip(("limb", "limb_effects", "geometric_scenarios", "periodic_control",
                           "mar2_morphology", "mar2_correlations", "mar2_windows", "mar2_pairs", "intensity_noise_scenarios"),
                           (limbs, effects, scenarios, periodic, morph, correlations, windows, pairs, noise)):
        table.to_csv(args.output/(name+".csv"), index=False)


if __name__ == "__main__":
    main()
