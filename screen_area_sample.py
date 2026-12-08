import argparse
import csv
import hashlib
import io
import math
import re
import tarfile
import urllib.request
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

NOAA = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_region_summaries/2023"
EXCLUDED = {13251, 13252}
ROW = re.compile(r"^\s*(\d{4,5})\s+([NS])(\d{2})([EW])(\d{2})\s+(\d+)\s+(\d+)\s+([A-Za-z]{3})\s+(\d+)\s+(\d+)\s+(.+?)\s*$")
NAME = re.compile(r"(2023\d{4})SRS\.txt$", re.I)


def report_rows(content, day):
    inside = False
    rows = []
    for line in content.splitlines():
        if line.startswith("I."):
            inside = "Regions with Sunspots" in line
        elif line.startswith(("IA.", "II.")):
            inside = False
        if not inside:
            continue
        m = ROW.match(line)
        if not m:
            continue
        number, ns, lat, ew, lon, carr, area, cls, extent, count, magnetic = m.groups()
        ar = int(number)
        if ar < 10000:
            ar += 10000
        lat = int(lat) * (1 if ns == "N" else -1)
        lon = int(lon) * (1 if ew == "W" else -1)
        cls = cls.upper()
        mu = math.cos(math.radians(lat)) * math.cos(math.radians(lon))
        rows.append(dict(date=day.isoformat(), noaa=ar, lat=lat, lon=lon, carrington=int(carr),
                         area=int(area), cls=cls, count=int(count), extent=int(extent),
                         mu_proxy=round(mu, 6), magnetic=magnetic,
                         source=f"{NOAA}/{day:%m}/{day:%Y%m%d}SRS.txt"))
    return rows


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def match(rows, maximum):
    eligible = [r for r in rows if r["noaa"] not in EXCLUDED and r["count"] == 1
                and r["cls"][0] in "AH" and 10 <= r["area"] <= 60
                and abs(r["lon"]) <= 30 and abs(r["lat"]) <= 30]
    a = [r for r in eligible if r["cls"][0] == "A"]
    h = [r for r in eligible if r["cls"][0] == "H"]
    options = []
    for p in a:
        for q in h:
            if p["noaa"] == q["noaa"]:
                continue
            ratio = max(p["area"], q["area"]) / min(p["area"], q["area"])
            delta_mu = abs(p["mu_proxy"] - q["mu_proxy"])
            if ratio > 1.5 or delta_mu > 0.05:
                continue
            score = abs(math.log(ratio)) + 4 * delta_mu
            options.append((score, p["date"], q["date"], p["noaa"], q["noaa"], p, q))
    options.sort(key=lambda t: t[:5])
    selected, used, counts = [], set(), {}
    for score, _, _, _, _, p, q in options:
        if p["noaa"] in used or q["noaa"] in used:
            continue
        area_bin = "10-19" if min(p["area"], q["area"]) < 20 else "20-39" if min(p["area"], q["area"]) < 40 else "40-60"
        if counts.get(area_bin, 0) >= maximum:
            continue
        pair = len(selected) // 2 + 1
        for row in (p, q):
            selected.append(dict(pair=pair, area_bin=area_bin, match_score=round(score, 6), **row))
        used.update((p["noaa"], q["noaa"]))
        counts[area_bin] = counts.get(area_bin, 0) + 1
    return eligible, selected


def transitions(rows):
    by_region = {}
    for r in rows:
        by_region.setdefault(r["noaa"], []).append(r)
    result = []
    for ar, seq in sorted(by_region.items()):
        if ar in EXCLUDED:
            continue
        seq.sort(key=lambda r: r["date"])
        for p, q in zip(seq, seq[1:]):
            if p["cls"][0] not in "CHDEF" or q["cls"][0] not in "AB":
                continue
            if (date.fromisoformat(q["date"]) - date.fromisoformat(p["date"])).days != 1:
                continue
            if max(abs(p["lon"]), abs(q["lon"])) > 35 or max(abs(p["lat"]), abs(q["lat"])) > 30:
                continue
            result.append(dict(noaa=ar, before=p["date"], after=q["date"], before_class=p["cls"],
                               after_class=q["cls"], before_area=p["area"], after_area=q["area"],
                               before_count=p["count"], after_count=q["count"], before_lat=p["lat"],
                               after_lat=q["lat"], before_lon=p["lon"], after_lon=q["lon"],
                               before_source=p["source"], after_source=q["source"]))
    return result


def self_test():
    sample = """I.  Regions with Sunspots.  Locations Valid at 15/2400Z
Nmbr Location Lo Area Z LL NN Mag Type
3275 N19W04 065 0020 Hax 01 01 Alpha
3276 S22E08 053 0010 Bxo 01 02 Beta
IA. H-alpha Plages without Spots.
3277 N10W32 094
II. Regions Due to Return
"""
    rows = report_rows(sample, date(2023, 4, 16))
    assert len(rows) == 2 and rows[0]["noaa"] == 13275 and rows[0]["lon"] == 4
    assert rows[1]["lat"] == -22 and rows[1]["lon"] == -8
    a = dict(rows[0], noaa=14000, cls="AXX")
    eligible, pairs = match([rows[0], a, rows[1]], 4)
    assert len(eligible) == 2 and len(pairs) == 2 and pairs[0]["cls"] == "AXX"
    print("Parser and matching self-test passed")


def fetch_noaa_reports(root):
    cache = root / "noaa_daily"
    cache.mkdir(exist_ok=True)
    records = []
    for i in range(365):
        day = date(2023, 1, 1) + timedelta(days=i)
        name = f"{day:%Y%m%d}SRS.txt"
        path = cache / name
        url = f"{NOAA}/{day:%m}/{name}"
        if path.exists():
            data = path.read_bytes()
        else:
            print(f"{i + 1}/365 {day}: downloading", flush=True)
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "sunspot-lab/1.0"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    data = response.read()
            except OSError as exc:
                raise RuntimeError(f"NOAA request failed: {url}. Previously downloaded reports are cached.") from exc
        content = data.decode("utf-8", errors="replace")
        if "Solar Region Summary" not in content or "Regions with Sunspots" not in content:
            raise ValueError(f"Unexpected report content: {url}")
        if not path.exists():
            temp = path.with_suffix(".tmp")
            temp.write_bytes(data)
            temp.replace(path)
        records.append((name, data))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in records:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results_area_sample"))
    parser.add_argument("--pairs-per-bin", type=int, default=4)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    raw = root / "2023_SRS.tar.gz"
    if args.archive:
        payload = args.archive.read_bytes()
    elif raw.exists():
        payload = raw.read_bytes()
    else:
        payload = fetch_noaa_reports(root)
        raw.write_bytes(payload)
    rows, seen = [], set()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive:
            m = NAME.search(member.name)
            if not member.isfile() or not m:
                continue
            day = datetime.strptime(m.group(1), "%Y%m%d").date()
            if day in seen:
                raise ValueError(f"Duplicate report: {day}")
            seen.add(day)
            with archive.extractfile(member) as stream:
                rows.extend(report_rows(stream.read().decode("utf-8", errors="replace"), day))
    if len(seen) < 350 or not rows:
        raise ValueError(f"Incomplete 2023 SRS archive: {len(seen)} reports, {len(rows)} rows")
    rows.sort(key=lambda r: (r["date"], r["noaa"]))
    eligible, pairs = match(rows, args.pairs_per_bin)
    change = transitions(rows)
    fields = list(rows[0])
    write_csv(root / "catalog.csv", rows, fields)
    write_csv(root / "eligible.csv", eligible, fields)
    write_csv(root / "matched_pairs.csv", pairs, ["pair", "area_bin", "match_score"] + fields)
    transition_fields = ["noaa", "before", "after", "before_class", "after_class", "before_area", "after_area",
                         "before_count", "after_count", "before_lat", "after_lat", "before_lon", "after_lon",
                         "before_source", "after_source"]
    write_csv(root / "transitions.csv", change, transition_fields)
    dates = {date(2023, 1, 1) + timedelta(days=i) for i in range(365)}
    summary = f"reports={len(seen)}\nrows={len(rows)}\neligible={len(eligible)}\npairs={len(pairs)//2}\ntransitions={len(change)}\nsha256={hashlib.sha256(payload).hexdigest()}\nmissing_dates={','.join(str(d) for d in sorted(dates-seen))}\n"
    (root / "summary.txt").write_text(summary, encoding="utf-8")
    files = ("catalog.csv", "eligible.csv", "matched_pairs.csv", "transitions.csv", "summary.txt")
    with zipfile.ZipFile(root / "area_sample_catalog.zip", "w", zipfile.ZIP_DEFLATED) as out:
        for name in files:
            out.write(root / name, name)
    print(summary)
    print((root / "area_sample_catalog.zip").resolve())


if __name__ == "__main__":
    main()
