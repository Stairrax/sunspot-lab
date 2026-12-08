import argparse
import hashlib
import json
import tarfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

SERIES = "hmi.ic_720s"
START = datetime(2021, 1, 20, 20, 10, 30)
FIRST_INDEX = 1229621
PILOT = (4, 22, 34)
KEYS = ["recnum", "quality", "crpix1", "crpix2", "cdelt1", "cdelt2",
        "crota2", "crln_obs", "crlt_obs", "dsun_obs", "rsun_obs"]


def checksum(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def inspect(path):
    result = {}
    with tarfile.open(path, "r:*") as archive:
        for member in archive:
            if member.isfile() and member.name.lower().endswith((".fits", ".fits.gz")):
                if member.name in result or member.size <= 0:
                    raise ValueError(f"Invalid FITS member: {member.name}")
                with archive.extractfile(member) as stream:
                    result[member.name] = checksum(stream)
    if len(result) != 1:
        raise ValueError(f"Expected exactly one continuum FITS in {path}, got {len(result)}")
    return result


def download(client, number, root):
    moment = START + timedelta(hours=4 * number)
    index = FIRST_INDEX + 20 * number
    folder = root / f"frame_{number + 1:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "metadata.json"
    archives = sorted(folder.glob("*.tar"))
    if manifest.exists() and len(archives) == 1:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["t_rec_index"] == index and inspect(archives[0]) == saved["fits_sha256"]:
            print(f"{number + 1}/37 cached", flush=True)
            return folder
    data = client.search(dates=[moment - timedelta(minutes=3),
                                moment + timedelta(minutes=3)],
                         series=SERIES, nb_res_max=10)
    selected = [x for x in data if int(x.t_rec_index) == index]
    if len(selected) != 1:
        raise ValueError(f"Expected one record at index {index}, got {len(selected)}")
    row = selected[0]
    print(f"{number + 1}/37 found record {index}; requesting metadata", flush=True)
    records = client.sdo_metadata_search(data_list=selected, keywords=KEYS)
    if len(records) != 1 or int(records[0]["recnum"]) != int(row.recnum):
        raise ValueError("Metadata does not match record")
    meta = dict(records[0])
    if any(meta.get(k) is None for k in KEYS):
        raise ValueError(f"Incomplete geometry: {index}")
    if int(meta["quality"]) != 0:
        raise ValueError(f"QUALITY is not zero: {index}")
    if not archives:
        client.get(data_list=selected, target_dir=str(folder), download_type="TAR")
        archives = sorted(folder.glob("*.tar"))
    if len(archives) != 1:
        raise ValueError(f"Expected one TAR in {folder}")
    hashes = inspect(archives[0])
    payload = dict(series=SERIES, t_rec_index=index, recnum=int(row.recnum),
                   catalog_date_obs=str(row.date_obs), catalog_url=str(row.url),
                   metadata=meta, missing_metadata=["rsun_ref"], fits_sha256=hashes)
    manifest.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"{number + 1}/37 verified {row.date_obs}", flush=True)
    return folder


def pack(folders, output):
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for folder in folders:
            for path in sorted(folder.iterdir()):
                if path.name == "metadata.json" or path.suffix == ".tar":
                    archive.write(path, f"{folder.name}/{path.name}")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"CRC error: {output}")
    print(output.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results_noaa12797"))
    args = parser.parse_args()
    from sitools2 import SdoClientMedoc
    client = SdoClientMedoc()
    args.output.mkdir(parents=True, exist_ok=True)
    numbers = range(37) if args.all else PILOT
    folders = [download(client, n, args.output / "frames") for n in numbers]
    if args.all:
        for i in range(0, len(folders), 3):
            pack(folders[i:i+3], args.output / f"noaa12797_part{i//3+1:02d}.zip")
    else:
        pack(folders, args.output / "noaa12797_pilot.zip")


if __name__ == "__main__":
    main()
