import argparse
import csv
import hashlib
import json
import shutil
import tarfile
import tempfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

SERIES = 'hmi.ic_720s'
KEYS = ['recnum','quality','crpix1','crpix2','cdelt1','cdelt2','crota2','crln_obs','crlt_obs','dsun_obs','rsun_obs']


def inspect(path):
    hashes = {}
    with tarfile.open(path,'r:*') as archive:
        for member in archive:
            if member.isfile() and member.name.lower().endswith(('.fits','.fits.gz')):
                if member.name in hashes or member.size <= 0:
                    raise ValueError('Invalid FITS member')
                with archive.extractfile(member) as f:
                    hashes[member.name] = hashlib.file_digest(f,'sha256').hexdigest()
    if len(hashes) != 1:
        raise ValueError('Expected exactly one FITS')
    return hashes


def download(client, stamp, targets, root):
    moment = datetime.fromisoformat(stamp)
    folder = root / moment.strftime('%Y%m%d_%H%M')
    if folder.exists():
        saved = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        archives = list(folder.glob('*.tar'))
        if saved['series'] != SERIES or saved['station_time_utc'] != stamp or len(archives) != 1 or inspect(archives[0]) != saved['fits_sha256']:
            raise ValueError(f'Unverified cached folder: {folder}')
        saved['targets'] = targets
        (folder/'metadata.json').write_text(json.dumps(saved,indent=2),encoding='utf-8')
        return folder
    data = client.search(dates=[moment-timedelta(minutes=15),moment+timedelta(minutes=15)],series=SERIES,nb_res_max=10)
    for row in sorted(data,key=lambda x: abs((x.date_obs-moment).total_seconds())):
        dt = (row.date_obs-moment).total_seconds()
        if abs(dt)>900:
            continue
        records = client.sdo_metadata_search(data_list=[row],keywords=KEYS)
        if len(records)!=1 or int(records[0]['recnum'])!=int(row.recnum):
            continue
        meta = dict(records[0])
        if any(meta.get(k) is None for k in KEYS) or int(meta['quality'])!=0:
            continue
        with tempfile.TemporaryDirectory(dir=root) as work:
            stage = Path(work)/'frame'
            stage.mkdir()
            client.get(data_list=[row],target_dir=str(stage),download_type='TAR')
            archives = list(stage.glob('*.tar'))
            if len(archives)!=1:
                raise ValueError('Expected exactly one TAR')
            saved = dict(series=SERIES,station_time_utc=stamp,catalog_date_obs=str(row.date_obs),delta_seconds=dt,recnum=int(row.recnum),t_rec_index=int(row.t_rec_index),catalog_url=str(row.url),metadata=meta,missing_metadata=['rsun_ref'],targets=targets,fits_sha256=inspect(archives[0]))
            (stage/'metadata.json').write_text(json.dumps(saved,indent=2,default=str),encoding='utf-8')
            shutil.move(str(stage),str(folder))
        return folder
    raise ValueError('No valid QUALITY=0 record within 15 minutes')



def read_plan(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    counts = {name: sum(row["split"] == name for row in rows) for name in
              ("development", "calibration_candidate", "holdout_candidate")}
    if len(rows) != 42 or counts != {"development": 8, "calibration_candidate": 22, "holdout_candidate": 12}:
        raise ValueError(f"Unexpected candidate split: {counts}")
    if len({row["noaa_candidate"] for row in rows}) != len(rows):
        raise ValueError("Repeated NOAA candidate")
    dates = {}
    targets = {}
    for row in rows:
        stamp = row["observation_time"]
        day = datetime.fromisoformat(stamp).date().isoformat()
        dates.setdefault(day, set()).add(row["split"])
        if row["split"] != "development":
            targets.setdefault(stamp, []).append(row)
    if any(len(splits) != 1 for splits in dates.values()):
        raise ValueError("Date shared by multiple splits")
    return targets


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def collect_hmi(targets, root):
    from sitools2 import SdoClientMedoc
    frames = root / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    client = SdoClientMedoc()
    items = sorted(targets.items())
    records = []
    for i in range(0, len(items), 3):
        batch = items[i:i+3]
        completed = []
        status = []
        for j, (stamp, rows) in enumerate(batch, i + 1):
            print(f"HMI {j}/{len(items)} {stamp}", flush=True)
            try:
                folder = download(client, stamp, rows, frames)
                completed.append(folder)
                entry = dict(station_time=stamp, status="ok", folder=folder.name, targets=rows)
            except Exception as exc:
                entry = dict(station_time=stamp, status="failed", error=str(exc), targets=rows)
                print(f"Failed: {exc}", flush=True)
            status.append(entry)
            records.append(entry)
        path = root / f"kisl_hmi_validation_part{i//3+1:02d}.zip"
        tmp = path.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("batch_manifest.json", json.dumps(status, indent=2, ensure_ascii=False))
            for folder in completed:
                for file in sorted(folder.iterdir()):
                    if file.name == "metadata.json" or file.suffix == ".tar":
                        archive.write(file, f"{folder.name}/{file.name}")
        with zipfile.ZipFile(tmp) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"ZIP CRC error: {tmp}")
        tmp.replace(path)
        print(path.resolve(), flush=True)
        write_json(root / "hmi_manifest.json", records)
    n = sum(record["status"] == "ok" for record in records)
    print(f"HMI completed {n}/{len(items)}", flush=True)
    return n == len(items)


def collect_obsun(targets, root, slots):
    import collect_obsun_kisl_pilot as obsun
    obsun.TARGETS = [
        (stamp[:10], stamp[11:16], int(row["noaa_candidate"]),
         f'{row["group"]}-{row["ind"]}', float(row["carr_lon"]), float(row["lat"]))
        for stamp, rows in sorted(targets.items()) for row in rows
    ]
    obsun.run(root, slots)
    result = json.loads((root / "observations.json").read_text(encoding="utf-8"))
    covered = []
    for target in result["targets"]:
        matching = [o for o in target["observations"]
                    if o.get("instrument") == "Photoheliograph"
                    and abs(o.get("delta_minutes", 1e9)) <= 15
                    and o.get("nearest_deg") is not None
                    and o["nearest_deg"] <= 0.35]
        covered.append(dict(noaa_candidate=target["noaa_candidate"],
                            has_close_station_candidate=bool(matching)))
    write_json(root / "coverage.json", covered)
    path = root / "obsun_kisl_validation.zip"
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(root / "obsun_kisl_pilot.zip") as original:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in original.namelist():
                archive.writestr(name, original.read(name))
            archive.write(root / "coverage.json", "coverage.json")
    with zipfile.ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC error")
    tmp.replace(path)
    print(path.resolve(), flush=True)
    n = sum(x["has_close_station_candidate"] for x in covered)
    print(f"ObsUn close station candidates {n}/{len(covered)}; identity and morphology NOT verified", flush=True)
    return n == len(covered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["hmi", "obsun", "both"], default="both")
    parser.add_argument("--plan", type=Path, default=Path(__file__).resolve().parent / "docs" / "area_decay" / "candidate_split.csv")
    parser.add_argument("--output", type=Path, default=Path("results_kisl_validation"))
    parser.add_argument("--slots", nargs="+", default=["09"], choices=[f"{n:02d}" for n in range(24)])
    parser.add_argument("--check-plan", action="store_true")
    args = parser.parse_args()
    targets = read_plan(args.plan)
    count = sum(map(len, targets.values()))
    print(f"Plan: {count} new candidates, {len(targets)} HMI observation times", flush=True)
    if args.check_plan:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    outcomes = []
    if args.source in ("obsun", "both"):
        try:
            outcomes.append(collect_obsun(targets, args.output / "obsun", list(dict.fromkeys(args.slots))))
        except Exception as exc:
            print(f"ObsUn failed: {exc}", flush=True)
            outcomes.append(False)
    if args.source in ("hmi", "both"):
        outcomes.append(collect_hmi(targets, args.output / "hmi"))
    if not all(outcomes):
        print("Partial results preserved. Send ZIP files and manifest; rerun to retry missing observations.", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
