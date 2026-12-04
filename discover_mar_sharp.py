import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from feb_mar_diagnostics import TABLES

SERIES = "hmi.sharp_cea_720s"
KEYS = ["HARPNUM", "T_REC", "T_OBS", "QUALITY", "NOAA_AR", "NOAA_ARS",
        "LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX", "CRLN_OBS"]


def nearest_slot(t_rec):
    moment = datetime.strptime(t_rec, "%Y.%m.%d_%H:%M:%S_TAI")
    midnight = moment.replace(hour=0, minute=0, second=0)
    seconds = (moment-midnight).total_seconds()
    slot = midnight+timedelta(seconds=720*round(seconds/720))
    return slot.strftime("%Y.%m.%d_%H:%M:%S_TAI")


def parse_time(value):
    return datetime.fromisoformat(str(value).replace(".", "-", 2).replace("_TAI", "").replace("_", "T"))


def discover(client, metadata, coordinates):
    rows, requests = [], []
    m = metadata.query("month == 3").sort_values("frame")
    if m.frame.tolist() != list(range(1, 14)):
        raise ValueError("Expected 13 fixed records")
    for row in m.itertuples():
        slot = nearest_slot(row.t_rec)
        query = f"{SERIES}[][{slot}]"
        print(f"Frame {row.frame}/13: {query}", flush=True)
        result = client.query(query, key=",".join(KEYS))
        if result is None or result.empty:
            requests.append(dict(frame=row.frame, requested=slot, n=0, status="no_records"))
            continue
        requests.append(dict(frame=row.frame, requested=slot, n=len(result), status="ok"))
        for r in result.to_dict("records"):
            if parse_time(r["T_REC"]) != parse_time(slot):
                raise ValueError(f"Unexpected T_REC {r['T_REC']} for {slot}")
            for track in ("mar5", "mar2"):
                c = coordinates[(coordinates.track == track)&(coordinates.frame == row.frame)]
                if len(c) != 1:
                    raise ValueError("Missing or duplicate continuum coordinate")
                lon = (float(c.carrington_longitude_deg.iloc[0])-float(r["CRLN_OBS"])+180)%360-180
                lat = float(c.latitude_deg.iloc[0])
                limits = [pd.to_numeric(r[k], errors="coerce") for k in ("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX")]
                known = all(pd.notna(v) for v in limits) and abs(limits[0]) <= 90 and abs(limits[1]) <= 90 and abs(limits[2]) <= 180 and abs(limits[3]) <= 180 and limits[0] <= limits[1] and limits[2] <= limits[3]
                candidate = known and limits[0]-2 <= lat <= limits[1]+2 and limits[2]-2 <= lon <= limits[3]+2
                rows.append(dict(frame=row.frame, track=track, requested=slot, continuum_t_rec=row.t_rec,
                                 target_lon_stonyhurst=lon, target_lat=lat,
                                 candidate=candidate, bounds_known=known, **r))
    return pd.DataFrame(rows), pd.DataFrame(requests)


def main():
    import drms

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results_mar_sharp_catalog"))
    args = parser.parse_args()
    metadata = pd.read_csv(TABLES/"feb_mar_fits_verified.csv")
    coordinates = pd.read_csv(TABLES/"feb_mar_spherical_coordinates.csv")
    result, requests = discover(drms.Client(), metadata, coordinates)
    args.output.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.output/"catalog.csv", index=False)
    requests.to_csv(args.output/"requests.csv", index=False)
    if not result.empty:
        candidates = result[result.candidate]
        print(candidates.groupby(["track", "HARPNUM"]).frame.nunique().to_string())
    print("Metadata only; no vector data downloaded. Candidate matches require WCS and polarity review.")


if __name__ == "__main__":
    main()
