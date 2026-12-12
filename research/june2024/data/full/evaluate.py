from pathlib import Path
import pandas as pd, numpy as np

root = Path(__file__).resolve().parent
train = pd.read_csv(root / "train.csv")
d = pd.read_csv(root / "review.csv")
labels = pd.read_csv(root / "labels.csv")
d = d.merge(labels, on="key", validate="one_to_one")
d = d[d.S.notna() & (d.visual != "uncertain")].set_index("key")
pairs = pd.read_csv(root / "pairs.csv")
pairs = pairs[pairs["first"].isin(d.index) & pairs["last"].isin(d.index)].copy()


def X(t):
    return t.A.to_numpy()[:, None] * np.column_stack(
        [np.ones(len(t)), np.log(t.A / 20), 1 - t.mu, t.S]
    )


coeff = []
metrics = []
rng = np.random.default_rng(202412)


def score(df, what):
    if df.empty:
        return
    e = df[["A", "M0", "M1", "M2"]].sub(df.B, axis=0).abs()
    g = e.groupby(df.group).mean()
    delta = (g.M2 - g.M1).to_numpy()
    boot = rng.choice(delta, (10000, len(g))).mean(axis=1)
    metrics.append(
        dict(
            r=r,
            t=t,
            kind=what,
            n=len(df),
            groups=len(g),
            **e.mean().to_dict(),
            diff=delta.mean(),
            lo=np.quantile(boot, 0.025),
            hi=np.quantile(boot, 0.975),
            wins=(delta < 0).sum(),
        )
    )


for r in [45, 39, 42, 48, 54, 30]:
    for t in [16] if r == 30 else [16, 14, 18]:
        tr = train[(train.radius == r) & (train.threshold == t / 100)].dropna(
            subset=["B"]
        )
        a = d.copy()
        a["B"] = a[f"b{r}_{t}"]
        for n, m in [(1, "M0"), (3, "M1"), (4, "M2")]:
            theta = np.linalg.lstsq(X(tr)[:, :n], tr.B, rcond=None)[0]
            coeff.append([r, t, m, len(tr), *theta])
            a[m] = X(a)[:, :n] @ theta
        v = pairs.copy()
        u = a.loc[v["first"]].reset_index(drop=True)
        w = a.loc[v["last"]].reset_index(drop=True)
        v = v.reset_index(drop=True)
        v["days_elapsed"] = (
            pd.to_datetime(w.time, format="mixed")
            - pd.to_datetime(u.time, format="mixed")
        ).dt.total_seconds() / 86400
        assert v.days_elapsed.between(0.5, 1.5).all()
        for c in ["A", "B", "M0", "M1", "M2"]:
            v[c] = (u[c] - w[c]) / v.days_elapsed
        if r == 45 and t == 16:
            a.to_csv(root / "predictions.csv")
            v.to_csv(root / "rates.csv", index=False)
            for label, part in a.groupby("visual"):
                score(part, label)
            score(v[v.ground_both], "ground")
            score(v[(v.B > 0) & (v.A > 0)], "both_positive")
            score(v[v.days >= 3], "long_catalog")
            score(a[a.instrument == "Photoheliograph"], "ground_area")
            rates = v[["first", "last", "group", "track"]].copy()
        rates[f"b{r}_{t}"] = v.B
        score(a.dropna(subset=["B"]), "area")
        score(v.dropna(subset=["B"]), "speed")
        score(v[v.B > 0], "decrease")
rates.to_csv(root / "sensitivity.csv", index=False)
pd.DataFrame(
    coeff, columns=["r", "t", "model", "train_n", "k0", "k1", "k2", "k3"]
).to_csv(root / "coefficients.csv", index=False)
z = pd.DataFrame(metrics)
z.to_csv(root / "metrics.csv", index=False)
print(z.query("r==45 and t==16").round(3).to_string(index=False))
for k, sub in z.query("r>=39").groupby("kind"):
    if len(sub) > 1:
        print(k, sub.n.min(), sub.n.max(), (sub.M2 < sub.M1).sum())
for cols in [rates.columns[4:-1], ["b30_16", "b45_16"]]:
    x = rates[cols].dropna()
    print(len(x), ((x.min(axis=1) < 0) & (x.max(axis=1) > 0)).sum())
