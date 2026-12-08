import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

from download_noaa12797_medoc import SERIES, KEYS, inspect, pack

PLAN = Path(__file__).resolve().parent / "docs" / "area_sample" / "matched_plan.csv"


def load_plan():
    with PLAN.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def download(client, day, targets, root):
    moment = datetime.fromisoformat(day) + timedelta(minutes=10, seconds=30)
    folder = root / day
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "metadata.json"
    archives = sorted(folder.glob("*.tar"))
    if manifest.exists() and len(archives) == 1:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved.get("date") == day and saved.get("series") == SERIES and inspect(archives[0]) == saved.get("fits_sha256"):
            saved["targets"] = targets
            manifest.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            print(f"{day}: cached", flush=True)
            return folder
    data = client.search(dates=[moment - timedelta(minutes=3), moment + timedelta(minutes=3)],
                         series=SERIES, nb_res_max=10)
    if len(data) != 1:
        raise ValueError(f"{day}: expected one catalogue record, got {len(data)}")
    selected = list(data)
    row = selected[0]
    records = client.sdo_metadata_search(data_list=selected, keywords=KEYS)
    if len(records) != 1 or int(records[0]["recnum"]) != int(row.recnum):
        raise ValueError(f"{day}: inconsistent metadata")
    meta = dict(records[0])
    if any(meta.get(k) is None for k in KEYS) or int(meta["quality"]) != 0:
        raise ValueError(f"{day}: incomplete geometry or nonzero QUALITY")
    if archives:
        raise ValueError(f"{day}: existing TAR has no verified matching manifest; inspect before reuse")
    client.get(data_list=selected, target_dir=str(folder), download_type="TAR")
    archives = sorted(folder.glob("*.tar"))
    if len(archives) != 1:
        raise ValueError(f"{day}: expected exactly one TAR")
    payload = dict(date=day, series=SERIES, t_rec_index=int(row.t_rec_index),
                   recnum=int(row.recnum), catalog_date_obs=str(row.date_obs),
                   catalog_url=str(row.url), metadata=meta, missing_metadata=["rsun_ref"],
                   targets=targets, fits_sha256=inspect(archives[0]))
    manifest.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"{day}: verified {row.date_obs}", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results_area_sample_hmi"))
    args = parser.parse_args()
    from sitools2 import SdoClientMedoc
    client = SdoClientMedoc()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = load_plan()
    targets = {}
    for row in plan:
        if args.all or row["pair"] in {"2", "5"}:
            targets.setdefault(row["date"], []).append(row)
    completed = []
    failures = []
    for day, rows in sorted(targets.items()):
        try:
            completed.append(download(client, day, rows, args.output / "frames"))
        except Exception as exc:
            failures.append(dict(date=day, error=str(exc)))
            print(f"{day}: {exc}", flush=True)
    (args.output / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    prefix = "area_matched" if args.all else "area_matched_pilot"
    for i in range(0, len(completed), 3):
        pack(completed[i:i+3], args.output / f"{prefix}_part{i//3+1:02d}.zip")
    print(f"Completed {len(completed)}/{len(targets)} dates; failures: {len(failures)}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
