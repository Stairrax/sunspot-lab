import numpy as np
from matplotlib.path import Path as PlotPath


def project(lon, lat, h):
    b, l, B = (
        np.deg2rad(lat),
        np.deg2rad(lon - h["crln_obs"]),
        np.deg2rad(h["crlt_obs"]),
    )
    x = np.cos(b) * np.sin(l)
    y = np.sin(b) * np.cos(B) - np.cos(b) * np.cos(l) * np.sin(B)
    z = np.sin(b) * np.sin(B) + np.cos(b) * np.cos(l) * np.cos(B)
    q = np.sin(np.deg2rad(h["rsun_obs"] / 3600))
    tx = np.rad2deg(np.arctan2(q * x, 1 - q * z)) * 3600
    ty = np.rad2deg(np.arctan2(q * y, np.hypot(1 - q * z, q * x))) * 3600
    a = np.deg2rad(h["crota2"])
    return (np.cos(a) * tx + np.sin(a) * ty) / h["cdelt1"] + h["crpix1"] - 1, (
        -np.sin(a) * tx + np.cos(a) * ty
    ) / h["cdelt2"] + h["crpix2"] - 1


def rings(obj, h, ix, iy):
    result = []
    for contour in [obj["contour"]] + [r["contour"] for r in obj.get("holes", [])]:
        c = np.asarray(contour, float)
        x, y = project(c[:, 0], c[:, 1], h)
        result.append(np.column_stack((x - ix + 70, y - iy + 70)))
    return result


def raster(rr, half=70):
    yy, xx = np.indices((2 * half + 1, 2 * half + 1))
    p = np.column_stack((xx.ravel(), yy.ravel()))
    ms = [
        PlotPath(np.vstack([r, r[0]]), closed=True).contains_points(p).reshape(xx.shape)
        for r in rr
    ]
    return ms[0] & ~np.logical_or.reduce(ms[1:]) if len(ms) > 1 else ms[0]


def station_window(obj,h,ix,iy,shift,half=50):
    rr=[u-70+shift for u in rings(obj,h,ix,iy)]
    extent=max(half,int(np.ceil(max(np.abs(u).max() for u in rr)))+2)
    full=raster([u+extent for u in rr],extent)
    start=extent-half
    side=2*half+1
    return full[start:start+side,start:start+side].copy(),int(full.sum())


def coverage(mask,station,total):
    if total < station.sum():
        raise ValueError("Invalid contour area")
    return (mask & station).sum()/max(1,mask.sum(),total)
