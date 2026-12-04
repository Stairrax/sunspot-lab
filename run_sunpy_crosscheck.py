import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sunpy.map
import astropy.units as u
from astropy.time import Time

from feb_mar_diagnostics import TABLES, find_fits, verify_header, sphere
from solar_motion import solar_coordinates, fit_rotation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("hmi_data"))
    parser.add_argument("--output", type=Path, default=Path("results_sunpy_crosscheck"))
    args = parser.parse_args()
    meta = pd.read_csv(TABLES/"feb_mar_fits_verified.csv")
    tracks = pd.read_csv(TABLES/"feb_mar_provisional_tracks.csv")
    paths = find_fits(args.data, meta)
    rows = []
    for row in meta.itertuples():
        print(f"Month {row.month}, frame {row.frame}", flush=True)
        m = sunpy.map.Map(str(paths[row.month, row.frame]))
        h = {str(k).upper(): v for k, v in m.meta.items()}
        verify_header(h, row._asdict())
        for s in tracks[(tracks.month == row.month) & (tracks.frame == row.frame)].itertuples():
            lon, lat, rt = solar_coordinates(m, s.x_px, s.y_px)
            own_lon, own_lat = sphere(s.x_px, s.y_px, h)
            ref = Time.strptime(h["T_OBS"].replace("_TAI", ""), "%Y.%m.%d_%H:%M:%S", scale="tai")
            rows.append(dict(track=s.track, frame=s.frame, reference_time=m.reference_date.tai.isot,
                             t_obs=ref.tai.isot, dt_seconds=(m.reference_date-ref).to_value(u.s),
                             sunpy_lon=lon, sunpy_lat=lat, spherical_lon=own_lon, spherical_lat=own_lat,
                             delta_lon=(lon-own_lon+180)%360-180, delta_lat=lat-own_lat,
                             roundtrip_px=rt))
    coords = pd.DataFrame(rows)
    summary = []
    for track in ("feb49", "feb57", "mar5", "mar2"):
        g = coords[coords.track == track].sort_values("frame")
        time = Time(g.reference_time.tolist(), scale="tai")
        t = (time-time[0]).to_value(u.day)
        tobs = Time(g.t_obs.tolist(), scale="tai")
        ts = (tobs-tobs[0]).to_value(u.day)
        a = fit_rotation(t, g.sunpy_lon.to_numpy())
        b = fit_rotation(ts, g.spherical_lon.to_numpy())
        summary.append(dict(track=track, n=len(g), sunpy_speed=a["sidereal_deg_day"],
                            spherical_speed=b["sidereal_deg_day"],
                            delta_speed=a["sidereal_deg_day"]-b["sidereal_deg_day"],
                            max_abs_delta_lon=g.delta_lon.abs().max(),
                            max_abs_delta_lat=g.delta_lat.abs().max(),
                            max_abs_dt_seconds=g.dt_seconds.abs().max()))
    args.output.mkdir(parents=True, exist_ok=False)
    coords.to_csv(args.output/"coordinates.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output/"summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
