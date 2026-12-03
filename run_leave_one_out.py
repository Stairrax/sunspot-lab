import csv
import json
import hashlib
from datetime import datetime
from pathlib import Path

from solar_motion import fit_rotation


ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    sources = [('jan01', ROOT/'docs/solar_motion/coordinates.csv'),
               ('jan08', ROOT/'docs/jan08_track/coordinates.csv')]
    output = ROOT/'results_leave_one_out'/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    results, summaries = [], []
    for series,path in sources:
        with path.open(encoding='utf-8-sig') as stream:
            data = list(csv.DictReader(stream))
        groups = {}
        for row in data:
            if row.get('available', 'True') != 'True':
                continue
            key = (row.get('region',series),float(row['threshold']),row['method'])
            groups.setdefault(key, []).append(row)
        for (region,threshold,method),rows in sorted(groups.items()):
            rows.sort(key=lambda r:float(r['days']))
            if len(rows)<4:
                continue
            days = [float(r['days']) for r in rows]
            lon = [float(r['carrington_lon_deg']) for r in rows]
            lat = [float(r['latitude_deg']) for r in rows]
            baseline = fit_rotation(days,lon)['sidereal_deg_day']
            lat_baseline = fit_rotation(days,lat)['carrington_drift_deg_day']
            speeds,latitudes = [],[]
            for i,row in enumerate(rows):
                keep = [j for j in range(len(rows)) if j!=i]
                speed = fit_rotation([days[j] for j in keep],[lon[j] for j in keep])['sidereal_deg_day']
                latitude = fit_rotation([days[j] for j in keep],[lat[j] for j in keep])['carrington_drift_deg_day']
                speeds.append(speed)
                latitudes.append(latitude)
                results.append(dict(series=series,region=region,threshold=threshold,method=method,
                                    excluded_frame=row['frame'],excluded_time_utc=row['time_utc'],n_remaining=len(keep),
                                    full_speed=baseline,loo_speed=speed,delta_speed=speed-baseline,
                                    full_latitude_drift=lat_baseline,loo_latitude_drift=latitude))
            summaries.append(dict(series=series,region=region,threshold=threshold,method=method,n=len(rows),
                                  full_speed=baseline,min_speed=min(speeds),max_speed=max(speeds),range_speed=max(speeds)-min(speeds),
                                  max_abs_change=max(abs(v-baseline) for v in speeds),
                                  full_latitude_drift=lat_baseline,min_latitude_drift=min(latitudes),max_latitude_drift=max(latitudes)))
    write_csv(output/'omissions.csv',results)
    write_csv(output/'summary.csv',summaries)
    (output/'provenance.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                                  for _,p in sources},indent=2))
    for row in summaries:
        if row['method']=='darkness' and row['threshold']==.65:
            print(row)
    print(output)


if __name__ == '__main__':
    main()
