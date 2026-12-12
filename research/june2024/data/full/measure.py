from plan import days, root as out
import numpy as np, pandas as pd, io, zipfile, tarfile, hashlib, json
from check_contours import project, raster, rings
from scipy.optimize import least_squares
from scipy.ndimage import label, find_objects, gaussian_filter
from scipy.spatial import cKDTree
from scipy.signal import correlate
from astropy.io import fits
from masks import select, threshold_mask, background, morphology_mask
import cv2
from scipy import ndimage as ndi


def middle(a, h):
    n = len(a) // 2
    return a[n - h : n + h + 1, n - h : n + h + 1]


def disk_op(a, r, maximum):
    n = len(a) - 2 * r
    result = np.full((n, n), -np.inf if maximum else np.inf, np.float32)
    op = cv2.dilate if maximum else cv2.erode
    combine = np.maximum if maximum else np.minimum
    previous = -1
    for dy in range(r + 1):
        dx = int(np.sqrt(r * r - dy * dy))
        if dx != previous:
            lines = op(a, np.ones((1, 2 * dx + 1), np.uint8))[:, r:-r]
            previous = dx
        combine(result, lines[r + dy : r + dy + n], out=result)
        if dy:
            combine(result, lines[r - dy : r - dy + n], out=result)
    return result


def response(sm, r, bg):
    patch = middle(sm, 50 + 2 * r).astype(np.float32)
    closed = disk_op(disk_op(patch, r, True), r, False)
    return (closed - middle(sm, 50)) / bg


rows = []
p = pd.read_csv(out / "tracks.csv")
a = pd.read_csv(out / "group_peaks.csv")
good = ~a.edge.to_numpy(bool)
y = a[["dx", "dy"]].to_numpy()


def design(x, z):
    return np.array([[1, 0, x, -z], [0, 1, z, x]])


B = np.array([design(x, z) for x, z in a[["X", "Y"]].to_numpy()])


def fit(idx, reg=0, base=None):
    base = np.zeros(4) if base is None else base
    return least_squares(
        lambda c: np.r_[
            (np.einsum("ijk,k->ij", B[idx], c) - y[idx]).ravel(),
            np.sqrt(reg) * (c - base),
        ],
        base,
        loss="soft_l1",
        f_scale=3,
    ).x


shifts = np.array(
    [
        (dx, dy)
        for dx in range(-9, 10)
        for dy in range(-9, 10)
        if dx * dx + dy * dy <= 8.36**2
    ]
)
shift_r = np.linalg.norm(shifts, axis=1)
zero = np.flatnonzero(shift_r == 0)[0]
base = fit(np.flatnonzero(good))
inventory = []
patches = {}
grid = []
summary = []
thumbs = {}
failures = []
settings = []
results = []
masks = {}
for path in sorted((out.parent / "upload").glob("june_*.zip")):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for name in sorted(n for n in z.namelist() if n.endswith("metadata.json")):
            m = json.loads(z.read(name))
            rec = m["recnum"]
            h = m["metadata"]
            date = m["station_time_utc"][:10]
            assert (
                m["series"] == "hmi.ic_720s"
                and h["quality"] == 0
                and abs(m["delta_seconds"]) <= 900
                and rec == h["recnum"]
            )
            fn, sha = next(iter(m["fits_sha256"].items()))
            tn = next(
                n
                for n in z.namelist()
                if n.startswith(name.split("/")[0] + "/") and n.endswith(".tar")
            )
            with tarfile.open(fileobj=io.BytesIO(z.read(tn))) as tar:
                buf = tar.extractfile(fn).read()
            assert hashlib.sha256(buf).hexdigest() == sha
            frame = fits.getdata(io.BytesIO(buf))
            assert frame.shape == (4096, 4096)
            inventory.append(
                dict(
                    date=date,
                    recnum=rec,
                    time=m["catalog_date_obs"],
                    delta=m["delta_seconds"],
                    sha=sha,
                    archive=path.name,
                )
            )
            pd.DataFrame(inventory).to_csv(out / "inventory.csv", index=False)
            subset = p[p.date == date]
            assert set(subset.observation_time) == {m["station_time_utc"]}
            radius = h["rsun_obs"] / h["cdelt1"]
            objs = days[date][0]["objects"]

            def read_patch(fp, x, y, b):
                return frame[y - b : y + b + 1, x - b : x + b + 1]

            fp = None

            def coords(x, y):
                return np.array(
                    [(x - h["crpix1"] + 1) / radius, (y - h["crpix2"] + 1) / radius]
                )

            peaks = {}
            for o in objs:
                if o["isUmbra"] or o["area"] < 5:
                    continue
                px, py = project(o["avgLon"], o["avgLat"], h)
                if np.linalg.norm(coords(px, py)) > 0.88:
                    continue
                ix, iy = round(px), round(py)
                tile = read_patch(None, ix, iy, 85).astype(float)
                if not np.isfinite(tile).all():
                    continue
                ref = raster(rings(o, h, ix, iy), 70)
                if not ref.any():
                    continue
                score = correlate(
                    np.clip(0.93 - tile / np.median(tile), 0, 0.45),
                    ref.astype(float),
                    "valid",
                    method="fft",
                ) / np.sqrt(ref.sum())
                peaks.setdefault(o["groupNumber"], []).append((coords(px, py), score))
            grp = []
            designs = []
            offsets = []
            for g, items in peaks.items():
                u, vv = np.unravel_index(
                    np.argmax(sum(it[1] for it in items)), (31, 31)
                )
                if min(u, vv, 30 - u, 30 - vv) == 0:
                    continue
                grp.append(g)
                designs.append(design(*np.mean([it[0] for it in items], axis=0)))
                offsets.append([vv - 15, u - 15])
            B = np.array(designs)
            y = np.array(offsets)
            for t in subset.to_dict("records"):
                ident = t["station_id"]
                key = t["key"]
                t.update(candidate_id=key, noaa_candidate=0)
                local = np.flatnonzero(np.asarray(grp) != t["group"])
                co = fit(local, 1, base) if len(local) >= 4 else base
                obj = next(
                    o for o in objs if o["objectID"] == ident and not o["isUmbra"]
                )
                x, y0 = project(obj["avgLon"], obj["avgLat"], h)
                xy = coords(x, y0)
                if np.linalg.norm(xy) > 0.86:
                    failures.append((key, "outer_disk"))
                    continue
                ix, iy = round(x), round(y0)
                r = dict(candidate_id=key, date=date, station_id=ident, noaa=0)

                def correction(px, py):
                    return (
                        design(
                            (px - h["crpix1"] + 1) / radius,
                            (py - h["crpix2"] + 1) / radius,
                        )
                        @ co
                    )

                v = correction(x, y0)
                rr0 = rings(obj, h, ix, iy)
                half = max(70, min(180, int(np.ceil(np.abs(rr0[0] - 70).max() + 35))))
                Y, X = np.indices((2 * half + 1, 2 * half + 1))
                rr = np.hypot(X - half, Y - half)
                backgrounds = {
                    "original": rr > half - 15,
                    "annulus": (rr >= half - 25) & (rr <= half - 10),
                    "outer_annulus": (rr >= half - 15) & (rr <= half - 2),
                }
                center = np.array([x - ix + half, y0 - iy + half]) + v
                queries = center + shifts
                cut = read_patch(fp, ix, iy, half).astype(float)
                if not np.all(np.isfinite(cut)):
                    failures.append((t["candidate_id"], "invalid_patch"))
                    continue
                ncent = []
                for o in objs:
                    if o["isUmbra"] or o["objectID"] == ident:
                        continue
                    nx, ny = project(float(o["avgLon"]), float(o["avgLat"]), h)
                    if abs(nx - ix) < half + 30 and abs(ny - iy) < half + 30:
                        ncent.append(
                            np.array([nx - ix + half, ny - iy + half])
                            + correction(nx, ny)
                        )
                ncent = np.array(ncent).reshape(-1, 2)
                outer = raster([x + half - 70 for x in rr0], half)
                dx0, dy0 = np.rint(v).astype(int)
                shifted = np.zeros_like(outer)
                oy, ox = np.where(outer)
                valid = (
                    (ox + dx0 >= 0)
                    & (ox + dx0 < 2 * half + 1)
                    & (oy + dy0 >= 0)
                    & (oy + dy0 < 2 * half + 1)
                )
                shifted[oy[valid] + dy0, ox[valid] + dx0] = True
                for bgname, ann in backgrounds.items():
                    norm = cut / np.median(cut[ann])
                    if bgname == "original":
                        vh = min(half, max(33, int(np.abs(rr0[0] - 70).max() + 12)))
                        cx, cy = np.clip(np.rint(center).astype(int), vh, 2 * half - vh)
                        thumbs[t["candidate_id"]] = (
                            norm[cy - vh : cy + vh + 1, cx - vh : cx + vh + 1],
                            center - [cx - vh, cy - vh],
                        )
                    for threshold in [0.80, 0.85, 0.90]:
                        labs, n = label(norm < threshold, structure=np.ones((3, 3)))
                        counts = np.bincount(labs.ravel())
                        ids = np.flatnonzero(counts >= 4)
                        ids = ids[ids != 0]
                        pts = []
                        trees = []
                        dists = []
                        selected_ids = []
                        slices = find_objects(labs)
                        for k in ids:
                            sl = slices[k - 1]
                            py, px = np.where(labs[sl] == k)
                            xy = np.column_stack((px + sl[1].start, py + sl[0].start))
                            tree = cKDTree(xy)
                            d = tree.query(queries)[0]
                            if d.min() > 24:
                                continue
                            pts.append(xy)
                            trees.append(tree)
                            dists.append(d)
                            selected_ids.append(k)
                        k = len(pts)
                        sizes = counts[np.array(selected_ids, dtype=int)]
                        pairs = np.full((k, k), np.inf)
                        for j in range(k):
                            for l in range(j + 1, k):
                                if np.any(
                                    pts[j].max(axis=0) + 6 < pts[l].min(axis=0)
                                ) or np.any(
                                    pts[l].max(axis=0) + 6 < pts[j].min(axis=0)
                                ):
                                    continue
                                pairs[j, l] = pairs[l, j] = (
                                    trees[j].query(pts[l])[0].min()
                                )
                        if k:
                            dist = np.stack(dists, axis=1)
                            anchor = dist.argmin(axis=1)
                            valid = dist[np.arange(len(queries)), anchor] <= 12
                            neigh = np.array(
                                [
                                    tree.query(ncent)[0].min() if len(ncent) else np.inf
                                    for tree in trees
                                ]
                            )
                        else:
                            dist = np.empty((len(queries), 0))
                            anchor = np.zeros(len(queries), int)
                            valid = np.zeros(len(queries), bool)
                            neigh = np.empty(0)
                        for gap in [4]:
                            member = np.zeros((len(queries), k), bool)
                            if k:
                                if gap:
                                    member = (
                                        (pairs[anchor] <= gap)
                                        & (dist <= 24)
                                        & (dist + 2 < neigh[None, :])
                                    )
                                member[np.arange(len(queries)), anchor] = True
                                member[~valid] = False
                            areas = member @ sizes
                            num = member.sum(axis=1)
                            nominal = member[zero]
                            mask = np.isin(
                                labs, np.array(selected_ids, dtype=int)[nominal]
                            )
                            area = int(areas[zero])
                            overlap = int((mask & shifted).sum())
                            same = (member == nominal).all(axis=1)
                            edge = bool(
                                mask[0, :].any()
                                or mask[-1, :].any()
                                or mask[:, 0].any()
                                or mask[:, -1].any()
                            )
                            comp_dist = float(dist[zero, anchor[zero]]) if k else np.inf
                            neighbor_claim = (
                                bool(
                                    np.any(
                                        nominal
                                        & (neigh <= np.maximum(3, dist[zero] + 2))
                                    )
                                )
                                if k
                                else False
                            )
                            st = dict(
                                **r,
                                background=bgname,
                                threshold=threshold,
                                gap_px=gap,
                                area_px=area,
                                n_components=int(num[zero]),
                                largest_fraction=float(sizes[nominal].max() / area)
                                if area
                                else np.nan,
                                edge=edge,
                                neighbor_claim=neighbor_claim,
                                overlap_fraction=overlap / area if area else np.nan,
                                station_coverage=overlap / shifted.sum()
                                if shifted.sum()
                                else np.nan,
                                half=half,
                                seed_distance_px=comp_dist,
                                all_min=int(areas.min()),
                                all_max=int(areas.max()),
                            )
                            for rad, tag in [(3, "r3"), (8.36, "r836")]:
                                sel = shift_r <= rad + 1e-8
                                ar = areas[sel]
                                st[tag + "_same_fraction"] = (
                                    float(same[sel].mean()) if area else np.nan
                                )
                                st[tag + "_area_dev"] = (
                                    float(np.max(np.abs(ar - area)) / area)
                                    if area
                                    else np.nan
                                )
                                st[tag + "_area_min"] = int(ar.min())
                                st[tag + "_area_max"] = int(ar.max())
                                st[tag + "_missing_fraction"] = float((ar == 0).mean())
                            settings.append(st)
                            if bgname == "original" and threshold == 0.85:
                                summary.append(st)
                nom = summary[-1]
                passed = bool(
                    nom["area_px"]
                    and not nom["edge"]
                    and not nom["neighbor_claim"]
                    and nom["r836_area_dev"] <= 0.10
                    and nom["r3_same_fraction"] == 1
                    and all(s["area_px"] > 0 for s in settings[-9:])
                    and nom["overlap_fraction"] >= 0.5
                    and nom["station_coverage"] >= 0.5
                )
                x0, y1 = np.array([x, y0]) + v
                ix, iy = round(x0), round(y1)
                patch = read_patch(None, ix, iy, 170).astype(float)
                if not np.isfinite(patch).all():
                    failures.append((key, "invalid_context"))
                    continue
                yy, xx = np.indices((101, 101))
                patch /= np.median(
                    middle(patch, 50)[np.maximum(abs(xx - 50), abs(yy - 50)) > 42]
                )
                central = middle(patch, 50)
                anchor = [50 + y1 - iy, 50 + x0 - ix]
                station = raster([ring - 20 + v for ring in rings(obj, h, ix, iy)], 50)
                mu = np.sqrt(
                    1
                    - (
                        (xx + ix - 49 - h["crpix1"]) ** 2
                        + (yy + iy - 49 - h["crpix2"]) ** 2
                    )
                    / radius**2
                )
                w = 1e6 / (2 * np.pi * radius**2 * mu)
                ma, sa = select(threshold_mask(central), anchor)

                def overlap(mask):
                    return (mask & station).sum() / max(1, mask.sum(), station.sum())

                row = dict(
                    **t,
                    time=m["catalog_date_obs"],
                    mu=mu[50, 50],
                    dx=v[0],
                    dy=v[1],
                    screen=passed,
                    status_A=sa,
                    A=w[ma].sum() if sa == "ok" else np.nan,
                    overlap_A=overlap(ma),
                )
                sm = ndi.gaussian_filter(patch, 0.7)
                bg = background(ndi.gaussian_filter(central, 0.7))[0]
                for rad in [45, 30, 39, 42, 48, 54]:
                    if rad != 45 and not row["eligible"]:
                        break
                    resp = response(sm, rad, bg)
                    for thr in [16] if rad == 30 else [16, 14, 18]:
                        mb, sb = select(morphology_mask(resp, thr / 100), anchor)
                        area = w[mb].sum() if sb == "ok" else np.nan
                        if rad == 45 and thr == 16:
                            row.update(
                                status_B=sb,
                                B=area,
                                overlap_B=overlap(mb),
                                eligible=bool(
                                    passed
                                    and sa == sb == "ok"
                                    and min(overlap(ma), overlap(mb)) >= 0.5
                                ),
                            )
                            masks[key] = np.stack([central, ma, mb, station]).astype(
                                "f"
                            )
                        row[f"b{rad}_{thr}"] = area
                results.append(row)
            print(date, len(results), sum(r["eligible"] for r in results), flush=True)
assert (
    len(results) == len(masks)
    and len(results) + len(failures)
    == p.date.isin([it["date"] for it in inventory]).sum()
)
assert len(settings) == 9 * len(results)
pd.DataFrame(results).to_csv(out / "areas.csv", index=False)
pd.DataFrame(settings).to_csv(out / "screen.csv", index=False)
pd.DataFrame(failures, columns=["key", "reason"]).to_csv(
    out / "excluded.csv", index=False
)
np.savez_compressed(out / "masks.npz", **masks)
