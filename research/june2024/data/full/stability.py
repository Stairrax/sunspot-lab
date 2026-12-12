from pathlib import Path
import pandas as pd, numpy as np

root = Path(__file__).resolve().parent
s = pd.read_csv(root / "sensitivity.csv")
r = pd.read_csv(root / "rates.csv")
assert r["first"].equals(s["first"])
u = s.iloc[:, 4:-1].dropna()
v = s.loc[u.index, ["first", "last", "group", "track"]].copy()


def flip(x):
    return (x.min(axis=1) < 0) & (x.max(axis=1) > 0)


v["radius_at_16"] = flip(u.filter(regex="_16$"))
v["threshold_at_45"] = flip(u.filter(regex="^b45_"))
v["joint"] = flip(u)
v["minimum"] = u.min(axis=1)
v["maximum"] = u.max(axis=1)
v["width"] = v.maximum - v.minimum
v.to_csv(root / "stability.csv", index=False)
print(v[v.joint].to_string(index=False))
print(v.width.median(), len(v))
for col in ["radius_at_16", "threshold_at_45", "joint"]:
    print(col, v[col].sum())
for label, sub in [("speed", r), ("decrease", r[r.B > 0])]:
    diff = ((sub.M2 - sub.B).abs() - (sub.M1 - sub.B).abs()).groupby(sub.group).mean()
    jack = (diff.sum() - diff) / (len(diff) - 1)
    print(label, jack.min(), jack.max())
