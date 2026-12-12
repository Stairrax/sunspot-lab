import re, json, zipfile, hashlib, math, csv
from pathlib import Path
from datetime import datetime

root = Path(__file__).resolve().parent
z = zipfile.ZipFile(root.parent / "upload/obsun_202406.zip")
assert z.testzip() is None
days = {}
for p in json.loads(z.read("manifest.json")):
    raw = z.read("pages/" + p["file"])
    assert hashlib.sha256(raw).hexdigest() == p["sha256"]
    payload = json.loads(
        re.search(
            rb'<script\b[^>]*\bid="data"[^>]*>(.*?)</script>', raw, re.S | re.I
        ).group(1)
    )
    layers = [l for l in payload["objectGroups"] if l["objectType"] == "SSKMAS"]
    days[p["date"]] = layers


def save(name, rows):
    with (root / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


spots = {}
for d, l in days.items():
    if not l:
        continue
    (layer,) = l
    stamp = datetime.strptime(layer["observationTime"], "%Y.%m.%d %H:%M:%S UTC")
    assert stamp.date().isoformat() == d
    objs = layer["objects"]
    for o in objs:
        if o["isUmbra"]:
            continue
        sid = o["objectID"]
        key = d + "_" + sid
        assert key not in spots
        u = [
            x["area"]
            for x in objs
            if x["isUmbra"] and x["objectID"].startswith(sid + "-")
        ]
        a = o["area"]
        spots[key] = dict(
            key=key,
            date=d,
            observation_time=stamp.isoformat(),
            instrument=layer["instrument"],
            group=o["groupNumber"],
            station_id=sid,
            lat=o["avgLat"],
            lon=o["avgLon"],
            area_msh=a,
            n_umbra=len(u),
            umbra_msh=sum(u) if u else "",
            S=1 - sum(u) / a if a and 0 < sum(u) <= a else "",
        )


def distance(a, b):
    return math.hypot(
        a["lat"] - b["lat"],
        ((a["lon"] - b["lon"] + 180) % 360 - 180)
        * math.cos(math.radians((a["lat"] + b["lat"]) / 2)),
    )


edges = {}
for a in spots.values():
    for b in spots.values():
        if (
            a["group"] == b["group"]
            and int(b["date"][-2:]) - int(a["date"][-2:]) == 1
            and distance(a, b) <= 1
        ):
            edges[a["key"], b["key"]] = distance(a, b)
from collections import Counter

left = Counter(a for a, b in edges)
right = Counter(b for a, b in edges)
links = {a: b for a, b in edges if left[a] == right[b] == 1}
pairs = []
tracks = []
for i, k in enumerate(sorted(set(links) - set(links.values())), 1):
    chain = [k]
    while chain[-1] in links:
        chain.append(links[chain[-1]])
    for a, b in zip(chain, chain[1:]):
        x, y = spots[a], spots[b]
        pairs.append(
            dict(
                track=i,
                days=len(chain),
                group=x["group"],
                first=a,
                last=b,
                distance=edges[a, b],
                S_both=x["S"] != "" and y["S"] != "",
                ground_both=x["instrument"] == y["instrument"] == "Photoheliograph",
                area_min=min(x["area_msh"], y["area_msh"]),
            )
        )
    for j in chain:
        tracks.append(dict(track=i, days=len(chain), **spots[j]))
save("catalog.csv", list(spots.values()))
save("tracks.csv", tracks)
save("pairs.csv", pairs)
print(
    len(spots), len(edges), len(links), len(tracks), len(set(x["group"] for x in pairs))
)
print(Counter(x["days"] for x in tracks))
for limit in [0, 5, 10, 20]:
    valid = [p for p in pairs if p["S_both"] and p["area_min"] >= limit]
    print(
        limit,
        len(valid),
        len(set(p["group"] for p in valid)),
        sum(p["ground_both"] for p in valid),
        sum(p["days"] >= 3 for p in valid),
    )
print(Counter(x["date"] for x in tracks))
