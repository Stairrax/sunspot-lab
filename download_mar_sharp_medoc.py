import argparse
import hashlib
import json
import tarfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

SERIES = "hmi.sharp_cea_720s"
HARPS = {9213, 9215}
SEGMENTS = {"Br", "Bt", "Bp", "Br_err", "Bt_err", "Bp_err", "continuum",
            "magnetogram", "bitmap", "conf_disambig", "Dopplergram"}
KEYS = ["recnum", "harpnum", "quality", "date__obs", "crpix1", "crpix2",
        "crval1", "crval2", "cdelt1", "cdelt2", "crln_obs", "crlt_obs",
        "dsun_obs", "rsun_obs"]
EXTRA = ["recnum", "ctype1", "ctype2", "cunit1", "cunit2", "t_rec",
         "t_obs", "rsun_ref", "crota2"]


def inspect_tar(path, records):
    expected = {(int(r["recnum"]), s) for r in records for s in SEGMENTS}
    found = set()
    hashes = {}
    with tarfile.open(path, "r:*") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".fits"):
                continue
            parts = Path(member.name).name.split(".")
            recnum = int(parts[3])
            key = recnum, parts[-2]
            if key not in expected or key in found or member.size <= 0:
                raise ValueError(f"Unexpected FITS: {member.name}")
            stream = archive.extractfile(member)
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            hashes[member.name] = digest.hexdigest()
            found.add(key)
    if found != expected:
        raise ValueError(f"Missing FITS in {path.name}: {expected - found}")
    return hashes


def get_metadata(client, selected):
    records = client.sdo_metadata_search(data_list=selected, keywords=KEYS)
    by_recnum = {int(r["recnum"]): dict(r) for r in records}
    expected = {int(x.recnum): int(x.harpnum) for x in selected}
    if len(records) != 2 or set(by_recnum) != set(expected):
        raise ValueError("Unexpected metadata records")
    for recnum, harp in expected.items():
        row = by_recnum[recnum]
        if any(row.get(k) is None for k in KEYS):
            raise ValueError(f"Incomplete WCS for {recnum}")
        if int(row["harpnum"]) != harp or int(row["quality"]) != 0:
            raise ValueError(f"Unexpected HARP or QUALITY for {recnum}")
    try:
        extra = client.sdo_metadata_search(data_list=selected, keywords=EXTRA)
        for row in extra:
            recnum = int(row["recnum"])
            if recnum in by_recnum:
                by_recnum[recnum].update(row)
        extra_error = None
    except Exception as exc:
        extra_error = str(exc)
    return list(by_recnum.values()), extra_error


def frame_download(client, frame, root, first):
    index = 1323600 + 20 * (frame - 1)
    moment = datetime(2023, 3, 14, 23, 58, 35) + timedelta(hours=4 * (frame - 1))
    slot = root / f"frame_{frame:02d}"
    slot.mkdir(parents=True, exist_ok=True)
    manifest = slot / "metadata.json"
    location = first if frame == 1 else slot
    archives = sorted(location.glob("*.tar"))
    if manifest.exists() and len(archives) == 1:
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous["frame"] == frame and previous["t_rec_index"] == index:
            if inspect_tar(archives[0], previous["records"]) == previous["fits_sha256"]:
                print(f"Frame {frame}/13: cached", flush=True)
                return
    print(f"Frame {frame}/13: record index {index}", flush=True)
    data = client.search(dates=[moment-timedelta(minutes=4), moment+timedelta(minutes=4)],
                         series=SERIES, nb_res_max=100)
    selected = [x for x in data if int(x.harpnum) in HARPS and int(x.t_rec_index) == index]
    if len(selected) != 2 or {int(x.harpnum) for x in selected} != HARPS:
        raise ValueError(f"Expected both HARPs at index {index}")
    records, extra_error = get_metadata(client, selected)
    if not archives:
        if frame == 1:
            raise FileNotFoundError(f"First TAR not found in {first}")
        client.get(data_list=selected, target_dir=str(slot), download_type="TAR")
        archives = sorted(slot.glob("*.tar"))
    if len(archives) != 1:
        raise ValueError(f"Expected one TAR in {location}")
    hashes = inspect_tar(archives[0], records)
    for row in records:
        x = next(x for x in selected if int(x.recnum) == int(row["recnum"]))
        row["catalog_date_obs"] = str(x.date_obs)
        row["t_rec_index"] = index
        row["catalog_url"] = str(x.url)
    payload = dict(frame=frame, series=SERIES, t_rec_index=index, records=records,
                   extra_metadata_error=extra_error, fits_sha256=hashes)
    manifest.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Frame {frame}/13: verified {len(hashes)} FITS", flush=True)


def package(root, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for part, frames in enumerate((range(1, 5), range(5, 8), range(8, 11), range(11, 14)), 1):
        output = destination / f"sharp_medoc_part{part}.zip"
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
            for frame in frames:
                slot = root / f"frame_{frame:02d}"
                paths = [slot / "metadata.json"]
                if frame != 1:
                    paths.extend(sorted(slot.glob("*.tar")))
                for path in paths:
                    archive.write(path, path.relative_to(root))
        with zipfile.ZipFile(output) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"ZIP CRC error: {output}")
        print(output, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("hmi_sharp_medoc"))
    parser.add_argument("--first", type=Path, default=Path("hmi_sharp_test"))
    parser.add_argument("--zip-dir", type=Path, default=Path("results_sharp_medoc"))
    args = parser.parse_args()
    from sitools2 import SdoClientMedoc
    client = SdoClientMedoc()
    for frame in range(1, 14):
        frame_download(client, frame, args.output, args.first)
    package(args.output, args.zip_dir)


if __name__ == "__main__":
    main()
