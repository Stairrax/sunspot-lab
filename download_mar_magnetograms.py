import argparse
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from astropy.io import fits
from astropy.time import Time
import astropy.units as u
from sunpy.net import Fido, attrs as a

from feb_mar_diagnostics import TABLES
from run_hmi_pilot import sha256


def validate(path, expected):
    with fits.open(path, memmap=False) as hdus:
        h = next((x.header for x in hdus if x.header.get("NAXIS1") == 4096
                  and x.header.get("NAXIS2") == 4096), None)
        if h is None:
            raise ValueError("Not a full-disk HMI image")
        description = " ".join(str(h.get(k, "")) for k in ("CONTENT", "BTYPE", "OBSERVABLE"))
        if "HMI" not in str(h.get("INSTRUME", "")).upper() or "magnetogram" not in description.lower():
            raise ValueError("Not an HMI magnetogram")
        if str(h.get("T_REC", "")).strip() != expected:
            raise ValueError(f"Wrong T_REC: {h.get('T_REC')}")
        if int(h.get("QUALITY", -1)) != 0:
            raise ValueError("Nonzero or absent QUALITY")
        if str(h.get("BUNIT", "")).strip().lower() not in ("g", "gauss"):
            raise ValueError("Unexpected magnetic field units")
        if abs(float(h.get("CADENCE", -1))-45) > 1e-6:
            raise ValueError("Expected 45-second cadence")
        if not str(h.get("T_OBS", "")).strip():
            raise ValueError("Missing T_OBS")
        return {k: str(h.get(k, "")) for k in (
            "T_REC", "T_OBS", "DATE-OBS", "QUALITY", "BUNIT", "CADENCE",
            "INSTRUME", "CONTENT", "CAMERA", "CTYPE1", "CTYPE2")}


def get_frame(row, slot):
    slot.mkdir(parents=True, exist_ok=True)
    existing = sorted([*slot.glob("*.fits"), *slot.glob("*.fits.gz")])
    for path in existing:
        try:
            return path, validate(path, row.t_rec)
        except (ValueError, OSError) as exc:
            print(f"Cached file skipped: {path.name}: {exc}", flush=True)
    moment = Time(row.date_obs, scale="utc")
    query = Fido.search(a.Time(moment-65*u.s, moment+65*u.s),
                        a.Instrument("HMI"), a.Physobs("LOS_magnetic_field"))
    candidates = []
    for block in query:
        for i in range(len(block)):
            record = block[i:i+1]
            desc = str(record)
            if "FileID" in block.colnames:
                desc = str(block["FileID"][i])
            candidates.append((row.t_rec.replace("_TAI", "") not in desc, record, desc))
    if not candidates:
        raise RuntimeError(f"No search results for {row.t_rec}")
    for _, record, desc in sorted(candidates, key=lambda x: x[0])[:10]:
        print("Trying:", desc, flush=True)
        with tempfile.TemporaryDirectory(dir=slot) as temp:
            result = Fido.fetch(record, path=str(Path(temp)/"{file}"), max_conn=1)
            if result.errors:
                print(result.errors, flush=True)
            for name in result:
                path = Path(name)
                try:
                    header = validate(path, row.t_rec)
                except (ValueError, OSError) as exc:
                    print("Rejected:", exc, flush=True)
                    continue
                target = slot/path.name
                if target.exists():
                    raise RuntimeError(f"Refusing to overwrite {target}")
                shutil.move(str(path), str(target))
                return target, header
    raise RuntimeError(f"No validated magnetogram for {row.t_rec}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("hmi_magnetograms_mar"))
    args = parser.parse_args()
    metadata = pd.read_csv(TABLES/"feb_mar_fits_verified.csv").query("month == 3").sort_values("frame")
    if metadata.frame.tolist() != list(range(1, 14)):
        raise ValueError("Expected 13 fixed March records")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for row in metadata.itertuples():
        print(f"Frame {row.frame}/13: {row.t_rec}", flush=True)
        path, header = get_frame(row, args.output/f"frame_{row.frame:02}")
        records.append(dict(frame=row.frame, file=str(path.relative_to(args.output)),
                            sha256=sha256(path), continuum_sha256=row.sha256, **header))
        (args.output/"manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print("Verified:", path.name, flush=True)
    print("13/13 magnetograms verified by exact T_REC, QUALITY and cadence.")


if __name__ == "__main__":
    main()
