import pandas as pd, numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment

root = Path(__file__).resolve().parent
a = pd.read_csv(root / "predictions.csv").set_index("key")
r = pd.read_csv(root / "rates.csv")
links = dict(zip(r["first"], r["last"]))
rows = []
for start in sorted(set(links) - set(links.values())):
    keys = [start]
    while keys[-1] in links:
        keys.append(links[keys[-1]])
    if len(keys) < 3:
        continue
    d = a.loc[keys]
    x = pd.to_datetime(d.time, format="mixed")
    t = (x - x.iloc[0]).dt.total_seconds() / 86400
    row = dict(
        track=d.track.iloc[0],
        group=d.group.iloc[0],
        start=start,
        last=keys[-1],
        n=len(d),
        days=t.iloc[-1],
    )
    for k in ["A", "B", "M0", "M1", "M2"]:
        row[k] = -np.polyfit(t, d[k], 1)[0]
    rows.append(row)
l = pd.DataFrame(rows)
l.to_csv(root / "slopes.csv", index=False)
print(l.round(2).to_string(index=False))
for sub in [l, l[l.B > 0]]:
    print(
        len(sub),
        sub.group.nunique(),
        sub[["A", "M0", "M1", "M2"]].sub(sub.B, axis=0).abs().mean(),
    )
matched = []
for first, second in [
    ("clear", "not_visible"),
    ("clear", "partial"),
    ("partial", "not_visible"),
]:
    x = a[a.visual == first]
    y = a[a.visual == second]
    size = np.abs(np.log(x.A.values[:, None] / y.A.values))
    ang = np.abs(x.mu.values[:, None] - y.mu.values)
    ok = (
        (ang <= 0.1)
        & (size <= np.log(1.25))
        & (x.group.values[:, None] != y.group.values)
    )
    i, j = linear_sum_assignment(np.where(ok, size + ang, 1e4))
    print(first, second, ok[i, j].sum())
    for u, v in zip(i, j):
        if ok[u, v]:
            matched.append(
                dict(
                    first=first,
                    second=second,
                    x=x.index[u],
                    y=y.index[v],
                    ratio=np.exp(size[u, v]),
                    delta_mu=ang[u, v],
                )
            )
pd.DataFrame(matched).to_csv(root / "matched.csv", index=False)
s = pd.read_csv(root / "sensitivity.csv")
z = s.iloc[:, 4:-1].dropna()
stable = (z.min(axis=1) > 0) | (z.max(axis=1) < 0)
for subset in [r.loc[z[stable].index], r.loc[z[z.min(axis=1) > 0].index]]:
    print(
        "stable",
        len(subset),
        subset[["A", "M0", "M1", "M2"]].sub(subset.B, axis=0).abs().mean(),
    )
