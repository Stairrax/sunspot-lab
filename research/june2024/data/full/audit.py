from pathlib import Path
import numpy as np, pandas as pd

root = Path(__file__).resolve().parent
a = pd.read_csv(root / "areas.csv")
c = pd.read_csv(root / "tracks.csv")
v = pd.read_csv(root / "inventory.csv")
q = pd.read_csv(root / "pairs.csv")
p = pd.read_csv(root / "predictions.csv")
r = pd.read_csv(root / "rates.csv")
s = pd.read_csv(root / "sensitivity.csv")
assert a.key.is_unique and v.sha.is_unique and v.date.is_unique and v.recnum.is_unique
l = c[c.date.isin(v.date)]
print(
    "frames, max sec, available, links, measured,screen,eligible",
    len(v),
    v.delta.abs().max(),
    len(l),
    sum(q["first"].isin(l.key) & q["last"].isin(l.key)),
    len(a),
    a.screen.sum(),
    a.eligible.sum(),
)
print(pd.read_csv(root / "excluded.csv").reason.value_counts())
print(
    "series, sign agreement",
    r.track.nunique(),
    [(k, int((np.sign(r[k]) == np.sign(r.B)).sum())) for k in ["A", "M0", "M1", "M2"]],
)
print(
    "long",
    sum(r["first"].isin(r["last"])),
    r.loc[r["first"].isin(r["last"]), "track"].nunique(),
)
print(
    "flip", s[s.b30_16 * s.b45_16 < 0][["track", "first", "last", "b30_16", "b45_16"]]
)
print("delta", p.groupby("visual").size())
print(
    r[["track", "first", "last", "A", "B", "M1", "M2"]].round(1).to_string(index=False)
)
