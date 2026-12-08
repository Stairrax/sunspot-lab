import argparse
import hashlib
import json
import math
import re
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

TARGETS = [
    ("2023-05-08", "02:50", 13296, "182-3", 137.72, 14.03),
    ("2023-05-08", "02:50", 13297, "184-3", 118.30, 6.90),
    ("2023-05-25", "02:43", 13310, "202-2", 280.23, -20.65),
    ("2023-05-26", "03:38", 13315, "208-3", 230.47, -16.90),
    ("2023-07-01", "03:17", 13356, "270-1", 98.62, -5.00),
    ("2023-07-01", "03:17", 13354, "267-10", 166.95, 16.70),
    ("2023-11-22", "05:13", 13496, "461-1", 10.73, 6.66),
    ("2023-11-22", "05:13", 13489, "452-8", 18.27, -15.78),
]


def parse_page(page):
    match = re.search(rb'<script\b[^>]*\bid=["\x27]data["\x27][^>]*>(.*?)</script>', page, re.S | re.I)
    if not match:
        raise ValueError("No map JSON in page")
    groups = json.loads(match.group(1).decode("utf-8"))["objectGroups"]
    return [g for g in groups if g.get("objectType") == "SSKMAS"]


def separation(lon1, lat1, lon2, lat2):
    a, b = map(math.radians, (lat1, lat2))
    d = math.radians((lon2 - lon1 + 180) % 360 - 180)
    h = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(d / 2) ** 2
    return math.degrees(2 * math.asin(math.sqrt(max(0, min(1, h)))))


def describe(day, clock, noaa, identifier, lon, lat, layers):
    expected = datetime.fromisoformat(day + "T" + clock)
    results = []
    for layer in layers:
        try:
            actual = datetime.strptime(layer["observationTime"], "%Y.%m.%d %H:%M:%S UTC")
            dt = (actual - expected).total_seconds() / 60
            objects = layer["objects"]
            ranked = sorted(
                (separation(lon, lat, float(obj["avgLon"]), float(obj["avgLat"])), index, obj)
                for index, obj in enumerate(objects)
                if obj.get("isUmbra") is False
            )
            nearby = [{"distance_deg": dist, "object": obj} for dist, _, obj in ranked if dist <= 1.0]
            nearest = ranked[0][0] if ranked else None
            gap = ranked[1][0] - nearest if len(ranked) > 1 else None
            flags = []
            if abs(dt) > 15:
                flags.append("time_mismatch")
            if layer.get("instrument") != "Photoheliograph":
                flags.append("instrument_not_confirmed_independent")
            if nearest is None or nearest > 0.35:
                flags.append("no_close_candidate")
            if gap is not None and gap < 0.20:
                flags.append("ambiguous_candidate")
            if ranked and nearest <= 0.35 and str(ranked[0][2]["objectID"]) != identifier:
                flags.append("identifier_differs")
            results.append({
                "page": layer["_page"], "observation_time": layer["observationTime"],
                "instrument": layer.get("instrument"), "delta_minutes": dt,
                "nearest_deg": nearest, "runner_gap_deg": gap,
                "flags": flags, "nearby": nearby,
                "status": "needs_review" if flags else "candidate_for_review",
            })
        except (KeyError, ValueError, TypeError) as exc:
            results.append({"page": layer["_page"], "error": str(exc)})
    return {"date": day, "catalogue_time": clock, "noaa_candidate": noaa,
            "catalogue_id": identifier, "catalogue_lon": lon, "catalogue_lat": lat,
            "observations": results}


def run(root, slots):
    root.mkdir(parents=True, exist_ok=True)
    pages = root / "pages"
    pages.mkdir(exist_ok=True)
    layers_by_day = {}
    manifest = []
    for day in sorted({row[0] for row in TARGETS}):
        seen = set()
        layers = []
        for slot in slots:
            name = f"{day}_{slot}"
            path = pages / (name + ".html")
            url = "https://obsun.ru/" + name
            try:
                if path.exists():
                    raw = path.read_bytes()
                else:
                    request = urllib.request.Request(url, headers={"User-Agent": "sunspot-lab research"})
                    with urllib.request.urlopen(request, timeout=20) as response:
                        raw = response.read(8 * 1024 * 1024 + 1)
                    if len(raw) > 8 * 1024 * 1024:
                        raise ValueError("Page exceeds size limit")
                parsed = parse_page(raw)
                if not parsed:
                    raise ValueError("SSKMAS layer absent")
                path.write_bytes(raw)
                digest = hashlib.sha256(raw).hexdigest()
                manifest.append({"url": url, "file": path.name, "sha256": digest, "status": "ok"})
                for layer in parsed:
                    identity = (layer.get("observationTime"), layer.get("instrument"),
                                hashlib.sha256(json.dumps(layer, sort_keys=True).encode()).hexdigest())
                    if identity not in seen:
                        seen.add(identity)
                        layer["_page"] = path.name
                        layers.append(layer)
                print(name, "OK", flush=True)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                manifest.append({"url": url, "status": "failed", "error": str(exc)})
                print(name, str(exc), flush=True)
            time.sleep(0.5)
        layers_by_day[day] = layers
    report = [describe(*target, layers_by_day[target[0]]) for target in TARGETS]
    payload = {"pages": manifest, "targets": report, "layers": layers_by_day}
    result = root / "observations.json"
    result.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    bundle = root / "obsun_kisl_pilot.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as out:
        out.write(result, result.name)
        for record in manifest:
            if record["status"] == "ok":
                out.write(pages / record["file"], "pages/" + record["file"])
    with zipfile.ZipFile(bundle) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP checksum failure")
    print(bundle.resolve(), flush=True)
    print("Successful pages:", sum(r["status"] == "ok" for r in manifest), "/", len(manifest), flush=True)


def self_test():
    assert abs(separation(359.9, 0, 0.1, 0) - 0.2) < 1e-8
    layer = {"objectType": "SSKMAS", "observationTime": "2023.05.08 02:50:00 UTC",
             "instrument": "Photoheliograph", "objects": [
                 {"objectID": "182-3", "avgLon": 137.72, "avgLat": 14.03, "isUmbra": False}
             ]}
    raw = ('<script id="data" type="application/json">' + json.dumps({"objectGroups": [layer]}) + "</script>").encode()
    layers = parse_page(raw)
    layers[0]["_page"] = "test.html"
    result = describe(*TARGETS[0], layers)
    assert result["observations"][0]["status"] == "candidate_for_review"
    layers[0]["instrument"] = "SDO/HMI"
    assert "instrument_not_confirmed_independent" in describe(*TARGETS[0], layers)["observations"][0]["flags"]
    print("Self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results_obsun_kisl_pilot"))
    parser.add_argument("--slots", nargs="+", default=["09"], choices=[f"{n:02d}" for n in range(24)])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if not args.self_test:
        run(args.output, list(dict.fromkeys(args.slots)))
