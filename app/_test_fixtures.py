"""Independent synthetic fixtures. No observational data or measured coefficients."""
from contextlib import contextmanager
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from astropy.io import fits
import numpy as np

import observations

MODELS = {"M0": (1.2, 0, 0, 0), "M1": (0.95, 0.04, 0.08, 0),
          "M2": (1.05, -0.07, 0.11, 0.18)}


def synthetic_frame(radius=11):
    row, col = np.indices((341, 341), dtype=np.float64)
    distance = np.hypot(row - 170.25, col - 170.4)
    return 1024 * (1 - 0.62 / (1 + np.exp((distance - radius) / 1.7)))


def synthetic_fits(radius=11, time="2000-01-01T04:30:00"):
    header = fits.Header({"CTYPE1": "HPLN-TAN", "CTYPE2": "HPLT-TAN",
                          "CUNIT1": "arcsec", "CUNIT2": "arcsec",
                          "CRVAL1": 0.0, "CRVAL2": 0.0, "CRPIX1": 250.0, "CRPIX2": 300.0,
                          "CDELT1": 0.5, "CDELT2": 0.5, "RSUN_OBS": 900.0,
                          "DATE-OBS": time, "TELESCOP": "Synthetic test fixture"})
    return fits.PrimaryHDU(synthetic_frame(radius), header)


@contextmanager
def data_location(root):
    cached = (observations.demo_rows, observations.local_observation,
              observations.coefficients, observations.local_paths)
    for func in cached:
        func.cache_clear()
    try:
        with patch.object(observations, "REFERENCE", root), patch.object(observations, "ROOT", root):
            yield
    finally:
        for func in cached:
            func.cache_clear()


def make_reference(root):
    demo = root / "demo"
    demo.mkdir()
    arrays = {}
    metadata = []
    for index, (radius, time) in enumerate(((11, "2000-01-01T04:30:00"),
                                            (8, "2000-01-02T01:42:00")), 1):
        key = f"{time[:10]}_synthetic-{index}"
        arrays[key] = synthetic_frame(radius)
        metadata.append(dict(key=key, time=time, ix=540, iy=610, anchor=[50.25, 50.4],
                             header={"crpix1": 1100, "crpix2": 1400,
                                     "cdelt1": 0.5, "cdelt2": 0.5, "rsun_obs": 900},
                             source="Synthetic test fixture", catalog_msh=15,
                             catalog_id=f"synthetic-{index}", S=0.6))
    (demo / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    np.savez_compressed(demo / "patches.npz", **arrays)
    reference = root / "reference"
    reference.mkdir()
    with (reference / "coefficients.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["r", "t", "model", "k0", "k1", "k2", "k3"])
        for name, coeffs in MODELS.items():
            writer.writerow([45, 16, name, *coeffs])
    (reference / "scores.csv").write_text(
        "kind,source,month,target,method,n,groups,mae\nrate,ground,Combined,T,A,3,2,4.25\n",
        encoding="utf-8")
    (reference / "contrasts.csv").write_text(
        "kind,source,month,target,contrast,n,groups,effect,lo,hi\n", encoding="utf-8")
    (reference / "synthetic_mae.csv").write_text("n,effect,lo,hi,mean_G,mean_other\n", encoding="utf-8")


class WithSyntheticReference:
    def setUp(self):
        super().setUp()
        root = Path(self.enterContext(TemporaryDirectory()))
        make_reference(root)
        self.enterContext(data_location(root))
