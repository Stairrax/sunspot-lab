import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label, map_coordinates

from feb_mar_diagnostics import TABLES, GEOMETRY_KEYS, CARRINGTON_RATE, sphere, project, find_fits, read_fits

SIGNS = {"mar5": -1, "mar2": 1}


def viewing_mu(x, y, h):
    a = np.deg2rad(h["CROTA2"])
    u = (x+1-h["CRPIX1"])*h["CDELT1"]
    v = (y+1-h["CRPIX2"])*h["CDELT2"]
    X = np.deg2rad((u*np.cos(a)-v*np.sin(a))/3600)
    Y = np.deg2rad((u*np.sin(a)+v*np.cos(a))/3600)
    q = X*X+Y*Y
    return np.sqrt(np.maximum(0, 1-(h["DSUN_OBS"]/h["RSUN_REF"])**2*q/(1+q)))


def component(z, xx, yy, px, py, threshold):
    labels, n = label(np.isfinite(z) & (z >= threshold))
    candidates = []
    for k in range(1, n+1):
        m = labels == k
        if m.sum() < 12:
            continue
        w = z[m]
        x, y = np.average(xx[m], weights=w), np.average(yy[m], weights=w)
        if np.hypot(x-px, y-py) <= 25:
            candidates.append((w.sum(), k))
    candidates.sort(reverse=True)
    if not candidates:
        return None, "no_component"
    if len(candidates) > 1 and candidates[1][0] >= .5*candidates[0][0]:
        return None, "ambiguous"
    m = labels == candidates[0][1]
    if m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any():
        return None, "boundary"
    return m, "ok"


def center(mask, weight, xx, yy, h):
    w = weight[mask]
    x = np.average(xx[mask], weights=w)
    y = np.average(yy[mask], weights=w)
    lon, lat = sphere(x, y, h)
    return dict(x=x, y=y, lon=lon, lat=lat, area=int(mask.sum()), weight_sum=w.sum())


def analyze(metadata, tracks, paths, reader=read_fits):
    hmi = metadata.query("month == 3").set_index("frame")
    seeds = {}
    reference = {}
    rows, partition = [], []
    for frame in range(1, 14):
        data, h = reader(paths[3, frame])
        ref = hmi.loc[frame]
        if (data.shape != (4096,4096) or h["QUALITY"] != 0
                or h["T_REC"] != ref.t_rec or h["CONTENT"] != "MAGNETOGRAM"
                or h["BUNIT"].lower() != "gauss" or h["CADENCE"] != 45):
            raise ValueError(f"Unexpected magnetic record {frame}")
        for key in GEOMETRY_KEYS:
            if h[key] != ref[key]:
                raise ValueError(f"Geometry mismatch {key}")
        for track, sign in SIGNS.items():
            if frame == 1:
                seed = tracks[(tracks.track == track) & (tracks.frame == 1)].iloc[0]
                seeds[track] = sphere(seed.x_px, seed.y_px, h)
            px, py = project(*seeds[track], h)
            ix, iy = round(px), round(py)
            yy, xx = np.mgrid[iy-45:iy+46, ix-45:ix+46]
            z = data[iy-45:iy+46,ix-45:ix+46].astype(float)*sign
            mu = viewing_mu(xx, yy, h)
            radial = z/mu
            if frame == 1:
                half = 110
                ry, rx = np.mgrid[iy-half:iy+half+1,ix-half:ix+half+1]
                raw = data[iy-half:iy+half+1,ix-half:ix+half+1].astype(float)*sign
                reference[track] = (raw/viewing_mu(rx, ry, h), ix-half, iy-half, h.copy())
            src, sx, sy, h0 = reference[track]
            lon, lat = sphere(xx, yy, h)
            ux, uy = project(lon, lat, h0)
            synthetic_radial = map_coordinates(src, [uy-sy, ux-sx], order=1, mode="constant", cval=np.nan)
            synthetic_los = synthetic_radial*mu

            for kind, field, corrected in (
                ("observed", z, radial),
                ("frozen", synthetic_los, synthetic_radial),
            ):
                for threshold in (300,500,750,1000):
                    fixed, status = component(field, xx, yy, px, py, threshold)
                    radial_mask, radial_status = component(corrected, xx, yy, px, py, threshold)
                    for method, mask, weight, reason in (
                        ("los", fixed, field, status),
                        ("fixed_radial_weight", fixed, corrected, status),
                        ("fixed_radial_area_weight", fixed, corrected/mu, status),
                        ("radial_threshold", radial_mask, corrected, radial_status),
                        ("radial_threshold_area_weight", radial_mask, corrected/mu, radial_status),
                    ):
                        row = dict(track=track, frame=frame, kind=kind, threshold=threshold, method=method, status=reason)
                        if mask is not None:
                            row.update(center(mask, weight, xx, yy, h))
                        rows.append(row)
                    if kind == "observed" and threshold == 500 and fixed is not None:
                        core = fixed & (z >= 750)
                        shell = fixed & (z < 750)
                        p = dict(track=track, frame=frame, mu_center=float(viewing_mu(px,py,h)),
                                 total_signal=z[fixed].sum(), core_signal=z[core].sum(), shell_signal=z[shell].sum())
                        for name, mask in (("core",core),("shell",shell)):
                            if mask.any():
                                p.update({name+"_"+k:v for k,v in center(mask,z,xx,yy,h).items()})
                        partition.append(p)
    return pd.DataFrame(rows), pd.DataFrame(partition)


def summarize(rows, coords):
    summary = []
    for (track,kind,threshold,method), g in rows.groupby(["track","kind","threshold","method"]):
        g = g[g.status == "ok"].sort_values("frame")
        if len(g) < 7 or g.frame.iloc[-1]-g.frame.iloc[0] < 6 or np.diff(g.frame).max()>2:
            continue
        b = rows[(rows.track==track)&(rows.kind==kind)&(rows.threshold==threshold)&(rows.method=="los")&(rows.status=="ok")]
        c = coords[(coords.track==track)&coords.frame.isin(g.frame)]
        paired = g.merge(b[["frame","lon"]],on="frame",suffixes=("","_los")).sort_values("frame")
        def speed(frames,lons):
            t=(np.asarray(frames)-7)/6
            return np.polyfit(t,np.rad2deg(np.unwrap(np.deg2rad(lons))),1)[0]+CARRINGTON_RATE
        v=speed(g.frame,g.lon)
        vc=speed(c.frame,c.carrington_longitude_deg) if kind=="observed" else np.nan
        valid_pair = len(paired)>=7 and paired.frame.iloc[-1]-paired.frame.iloc[0]>=6 and np.diff(paired.frame).max()<=2
        d=speed(paired.frame,paired.lon)-speed(paired.frame,paired.lon_los) if valid_pair else np.nan
        summary.append(dict(track=track,kind=kind,threshold=threshold,method=method,n=len(g),
                            common_los=len(paired),speed=v,ic_speed=vc,delta_ic=v-vc,
                            paired_delta_los=d,frozen_bias=v-CARRINGTON_RATE if kind=="frozen" else np.nan))
    return pd.DataFrame(summary)



def partition_summary(partition, metadata):
    rows = []
    headers = metadata.query("month == 3").set_index("frame")
    for track, g in partition.groupby("track"):
        g = g.sort_values("frame")
        if g.frame.tolist() != list(range(1,14)):
            raise ValueError("Incomplete partition")
        f = (g.core_signal/g.total_signal).to_numpy()
        t = (g.frame.to_numpy()-7)/6

        def rate(lon):
            return np.polyfit(t,np.rad2deg(np.unwrap(np.deg2rad(lon))),1)[0]+CARRINGTON_RATE

        core = g[["core_x","core_y"]].to_numpy()
        shell = g[["shell_x","shell_y"]].to_numpy()
        mixed = core*f[:,None]+shell*(1-f[:,None])
        fixed = core*f[0]+shell*(1-f[0])
        lons = [sphere(*xy,headers.loc[i])[0] for xy,i in zip(mixed,g.frame)]
        fixed_lons = [sphere(*xy,headers.loc[i])[0] for xy,i in zip(fixed,g.frame)]
        rows.append(dict(track=track,core_fraction_first=f[0],core_fraction_last=f[-1],
            signal_last_first=g.total_signal.iloc[-1]/g.total_signal.iloc[0],
            core_speed=rate(g.core_lon),shell_speed=rate(g.shell_lon),
            combined_speed=rate(lons),fixed_fraction_speed=rate(fixed_lons),
            fixed_fraction_delta=rate(fixed_lons)-rate(lons),
            first_separation_deg=g.shell_lon.iloc[0]-g.core_lon.iloc[0],
            last_separation_deg=g.shell_lon.iloc[-1]-g.core_lon.iloc[-1]))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("hmi_magnetograms_mar"))
    parser.add_argument("--output",type=Path,default=Path("results_magnetic_projection"))
    args=parser.parse_args()
    metadata,tracks,coords=[pd.read_csv(TABLES/name) for name in (
        "feb_mar_fits_verified.csv","feb_mar_provisional_tracks.csv","feb_mar_spherical_coordinates.csv")]
    expected=pd.read_csv(TABLES.parent/"mar_magnetic"/"input_hashes.csv").assign(month=3)
    if expected.frame.tolist()!=list(range(1,14)) or expected.continuum_sha256.tolist()!=metadata.query("month==3").sort_values("frame").sha256.tolist():
        raise ValueError("Unexpected input manifest")
    paths=find_fits(args.data,expected)
    rows,part=analyze(metadata,tracks,paths)
    result=summarize(rows,coords)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,table in (("matches",rows),("partition",part),("summary",result),("partition_summary",partition_summary(part,metadata))):
        table.to_csv(args.output/(name+".csv"),index=False)


if __name__=="__main__":
    main()
