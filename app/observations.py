from dataclasses import dataclass
from contextlib import ExitStack
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import csv
import gzip
import json
import re
import warnings

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.utils.exceptions import AstropyWarning
from PIL import Image

from science import REFERENCE, SolarGeometry, InputError, engine_geometry, number

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz", ".fz")


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=1)
def coefficients():
    path = REFERENCE / "reference/coefficients.csv"
    if not path.is_file():
        return {}
    return {
        row["model"]: [float(row[key] or 0) for key in ("k0", "k1", "k2", "k3")]
        for row in read_table(path)
        if (row["r"], row["t"]) == ("45", "16")
    }


def utc_time(header):
    for key in ("T_OBS", "DATE-OBS", "DATE_OBS", "T_REC"):
        raw = str(header.get(key, "")).strip()
        match = re.fullmatch(r"(\d{4})[.-](\d{2})[.-](\d{2})[T_ ]([\d:.]+)_(TAI|UTC)", raw)
        if match:
            a, b, c, clock, scale = match.groups()
            raw = f"{a}-{b}-{c}T{clock}"
        else:
            scale = str(header.get("TIMESYS", "UTC")).lower() if not raw.endswith("Z") else "utc"
        if raw:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", AstropyWarning)
                    t = Time(raw.removesuffix("Z").replace(" ", "T"), format="isot", scale=scale.lower())
                    t.precision = 6
                    return t.utc.isot + "Z", key, str(header[key]), float(t.tai.jd1 - 2451545 + t.tai.jd2)
            except ValueError:
                pass
    return None, None, None, None


@dataclass
class Observation:
    name: str
    frame: np.ndarray
    header: fits.Header
    geometry: SolarGeometry | None
    dataset: str
    origin: str
    offset: tuple = (0, 0)
    reference: dict | None = None
    geometry_issue: str | None = None
    geometry_detail: str | None = None

    def metadata(self):
        time, key, time_raw, tai_day = utc_time(self.header)
        quality = self.header.get("QUALITY")
        if isinstance(quality, str):
            try:
                quality = int(quality, 16 if quality.strip().lower().startswith("0x") else 10)
            except ValueError:
                quality = None
        height, width = self.frame.shape
        source = self.header.get("TELESCOP") or self.header.get("INSTRUME")
        allowed = ("CTYPE1 CTYPE2 CUNIT1 CUNIT2 CRPIX1 CRPIX2 CRVAL1 CRVAL2 CDELT1 CDELT2 "
                   "CROTA2 RSUN_OBS DSUN_OBS CRLT_OBS CRLN_OBS BUNIT INSTRUME TELESCOP "
                   "CONTENT TIMESYS QUALITY T_REC T_OBS DATE-OBS").split()
        wcs_keys = [f"{kind}{i}_{j}" for kind in ("PC", "CD") for i in (1, 2) for j in (1, 2)]
        return dict(name=self.name, width=width, height=height, source=source,
                    time=time, time_key=key, time_raw=time_raw, tai_day=tai_day,
                    quality=quality, origin=self.origin, dataset=self.dataset, offset=self.offset,
                    reference_source=self.reference["source"] if self.reference else None,
                    disk_radius_px=self.geometry.radius if self.geometry else None,
                    geometry_issue=self.geometry_issue, geometry_detail=self.geometry_detail,
                    header={k: self.header[k] for k in allowed + wcs_keys if k in self.header
                            and (not isinstance(self.header[k], float) or np.isfinite(self.header[k]))})


def open_fits(file, name, dataset, origin):
    with ExitStack() as stack:
        stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore", AstropyWarning)
        stream = stack.enter_context(open(file, "rb")) if isinstance(file, (str, Path)) else file
        start = stream.tell()
        magic = stream.read(2)
        stream.seek(start)
        if magic == bytes([31, 139]):
            stream = stack.enter_context(gzip.GzipFile(fileobj=stream))
        hdus = stack.enter_context(fits.open(stream, memmap=False))
        for hdu in hdus:
            if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
                continue
            if len(hdu.shape) != 2 or not all(hdu.shape):
                continue
            if max(hdu.shape) > 8192 or np.prod(hdu.shape) > 40_000_000:
                raise InputError("fits_dimensions")
            image = np.array(hdu.data, copy=True)
            image.setflags(write=False)
            header = hdus[0].header.copy()
            if hdu is not hdus[0]:
                header.extend(hdu.header, update=True)
            try:
                geometry = SolarGeometry.from_header(header)
            except engine_geometry.GeometryError as exc:
                return Observation(name, image, header, None, dataset, origin,
                                   geometry_issue=exc.code, geometry_detail=exc.detail)
            return Observation(name, image, header, geometry, dataset, origin)
    raise InputError("fits_image_missing")


def render_preview(frame, patch=False):
    height, width = frame.shape
    sample = frame[::max(1, height // 256), ::max(1, width // 256)]
    finite = sample[np.isfinite(sample)]
    positive = finite[finite > 0]
    if positive.size:
        finite = positive
    if finite.size:
        lo, hi = np.percentile(finite, [1 if patch else 0.1, 99.8])
    else:
        lo, hi = 0, 1
    if hi <= lo:
        hi = lo + 1
    stride = max(1, (max(frame.shape) + 1799) // 1800)
    display = frame[::stride, ::stride]
    values = np.nan_to_num((display.astype(float) - lo) / (hi - lo),
                           nan=0.0, posinf=0.0, neginf=0.0)
    rgb = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    image = Image.fromarray(rgb)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@lru_cache(maxsize=1)
def demo_rows():
    root = REFERENCE / "demo"
    if not (root / "metadata.json").is_file() or not (root / "patches.npz").is_file():
        return {}
    return {f"demo-{i}": row for i, row in enumerate(
        json.loads((root / "metadata.json").read_text(encoding="utf-8")), 1)}


@lru_cache(maxsize=1)
def local_paths():
    return {f"local-{i}": file for i, file in enumerate(
        sorted(p for p in (ROOT / "hmi_data").rglob("*")
               if p.is_file() and p.name.lower().endswith(SUFFIXES)), 1)}


def source_list():
    return [
        {"id": key, "label": row["time"][:19] + " UTC · " + row["key"].split("_")[1],
         "dataset": "reference", "time": row["time"].replace(" ", "T") + "Z"}
        for key, row in demo_rows().items()
    ] + [{"id": key, "label": file.name, "dataset": "local"} for key, file in local_paths().items()]


@lru_cache(maxsize=3)
def local_observation(key):
    if key not in demo_rows():
        file = local_paths()[key]
        return open_fits(file, file.name, "local", file.relative_to(ROOT).as_posix())
    row = demo_rows()[key]
    with np.load(REFERENCE / "demo/patches.npz", allow_pickle=False) as archive:
        frame = archive[row["key"]]
    frame.setflags(write=False)
    h = fits.Header({k.upper(): v for k, v in row["header"].items()})
    h.update({"CTYPE1": "HPLN-TAN", "CTYPE2": "HPLT-TAN",
              "CUNIT1": "arcsec", "CUNIT2": "arcsec", "CRVAL1": 0.0, "CRVAL2": 0.0,
              "TELESCOP": "SDO/HMI (reference README)", "DATE-OBS": row["time"].replace(" ", "T")})
    return Observation(row["key"], frame, h, SolarGeometry.from_header(h), "reference",
                       "prototype_reference/demo/patches.npz:" + row["key"],
                       (row["ix"] - 170, row["iy"] - 170), row)


def reference_spot(obs):
    if not obs.reference:
        return None
    row = obs.reference
    source_id = row["key"].partition("_")[2] or row["key"]
    catalog_id = row.get("catalog_id", source_id if
                         row.get("catalog_msh") is not None or row.get("S") is not None else None)
    return {"key": row["key"], "spot": source_id, "source_spot_id": source_id,
            "catalog_id": catalog_id, "x": row["anchor"][1] + 120, "y": row["anchor"][0] + 120}


def research():
    reference = REFERENCE / "reference"
    if not all((reference / name).is_file() for name in ("scores.csv", "contrasts.csv", "synthetic_mae.csv")):
        return {"available": False, "source": None, "metrics": [], "calibration": [], "experiments": []}
    scores = read_table(reference / "scores.csv")
    contrasts = read_table(reference / "contrasts.csv")
    artificial = read_table(reference / "synthetic_mae.csv")
    return {
        "available": True, "source": "prototype_reference/reference",
        "metrics": [{"kind": r["kind"], "method": r["method"], "n": int(r["n"]),
                     "groups": int(r["groups"]), "mae": number(r["mae"])}
                    for r in scores if (r["source"], r["month"], r["target"]) == ("ground", "Combined", "T")],
        "calibration": [{"kind": r["kind"], "month": r["month"], "source": r["source"],
                         "n": int(r["n"]), "groups": int(r["groups"]),
                         **{k: number(r[k]) for k in ("effect", "lo", "hi")}}
                        for r in contrasts if r["target"] == "B" and r["contrast"] == "M2-M1"],
        "experiments": [r | {k: number(r[k]) for k in ("n", "effect", "lo", "hi", "mean_G", "mean_other")}
                        for r in artificial],
    }
