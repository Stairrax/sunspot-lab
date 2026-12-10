import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError

MODELS = ("M0", "M1", "M2")
PERIODS = {
    "mar2": [("late", 7, 13)],
    "mar5": [("late", 7, 13)],
    "NOAA12797": [("transition", 14, 25), ("late", 26, 37)],
}
FLAGS = ("identity_verified", "morphology_verified", "geometry_verified",
         "same_measurand_verified", "recurrence_verified")


def features(d, model):
    a = d["A"].to_numpy(dtype=float)
    values = []
    if model in ("M1", "M2"):
        values.extend((np.log(a / 20), 1 - d["mu"].to_numpy(dtype=float)))
    if model == "M2":
        values.append(d["S"].to_numpy(dtype=float))
    return np.column_stack(values) if values else np.empty((len(d), 0))


def design(d, model):
    a = d["A"].to_numpy(dtype=float)
    return a[:, None] * np.column_stack((np.ones(len(d)), features(d, model)))


def validate_numeric(d, structure=False):
    names = ["A", "B", "mu", "elapsed_days"] + (["S"] if structure else [])
    if not set(names).issubset(d.columns):
        raise ValueError(f"Missing columns: {set(names) - set(d.columns)}")
    x = d[names].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite measurements or features")
    if (d[["A", "B"]] <= 0).any().any() or not d["mu"].between(0, 1, inclusive="right").all():
        raise ValueError("Invalid area or mu")
    if structure and not d["S"].between(0, 1).all():
        raise ValueError("Invalid structural fraction")


def fit(train, model):
    x = design(train, model)
    c, _, rank, s = np.linalg.lstsq(x, train["B"], rcond=None)
    if rank != x.shape[1]:
        raise ValueError(f"{model}: rank deficient ({rank}/{x.shape[1]})")
    return c, float(s[0] / s[-1])


def support(train, test, model):
    if model == "M0":
        model = "M1"
    a, b = features(train, model), features(test, model)
    box = ((b >= a.min(axis=0)) & (b <= a.max(axis=0))).all(axis=1)
    try:
        hull = Delaunay(a).find_simplex(b, tol=1e-10) >= 0
    except QhullError:
        hull = np.zeros(len(b), dtype=bool)
    return box, hull


def rate(t, area):
    if len(t) < 2 or len(np.unique(t)) < 2:
        return float("nan")
    return -float(np.polyfit(t, area, 1)[0])


def endpoint(t, area):
    if len(t) < 2 or t[-1] <= t[0]:
        return float("nan")
    return float((area[0] - area[-1]) / (t[-1] - t[0]))


def evaluate(train, test, model):
    test = test.sort_values("elapsed_days")
    c, condition = fit(train, model)
    y = test["B"].to_numpy(dtype=float)
    t = test["elapsed_days"].to_numpy(dtype=float)
    pred = design(test, model) @ c
    box, hull = support(train, test, model)
    invalid = int((pred <= 0).sum())
    result = dict(model=model, n_train=len(train), n_test=len(test),
                  condition=condition, box_support=int(box.sum()), hull_support=int(hull.sum()),
                  nonpositive=invalid, status="invalid_nonpositive" if invalid else "diagnostic",
                  min_pred=float(pred.min()), coefficients=";".join(f"{v:.17g}" for v in c),
                  mape_pct=float(np.mean(np.abs(pred - y) / y) * 100),
                  rate_error=abs(rate(t, pred) - rate(t, y)),
                  endpoint_error=abs(endpoint(t, pred) - endpoint(t, y)))
    return result


def pilot(data):
    validate_numeric(data)
    if data.duplicated(["track", "frame"]).any():
        raise ValueError("Duplicate track/frame")
    if set(data.track) != set(PERIODS):
        raise ValueError("Unexpected pilot tracks")
    results = []
    for mode in ("within_series", "heldout_track_mixed", "heldout_single_spot"):
        for track, windows in PERIODS.items():
            if mode == "heldout_single_spot" and track == "NOAA12797":
                continue
            mask = data.calibration.astype(str).str.lower().eq("true")
            mask &= data.track.eq(track) if mode == "within_series" else data.track.ne(track)
            if mode == "heldout_single_spot":
                mask &= data.track.ne("NOAA12797")
            train = data[mask]
            for period, start, end in windows:
                test = data[data.track.eq(track) & data.frame.between(start, end)]
                for model in MODELS[:2]:
                    r = evaluate(train, test, model)
                    results.append(dict(mode=mode, track=track, period=period,
                                        train_tracks=";".join(sorted(train.track.unique())), **r))
    return pd.DataFrame(results)


def verified(data):
    required = {"region_cluster", "track", "frame", "split", "calibration", "measurand", *FLAGS}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing verified schema: {required - set(data.columns)}")
    validate_numeric(data, structure=True)
    for col in FLAGS:
        if not data[col].astype(str).str.lower().eq("true").all():
            raise ValueError(f"Unverified rows: {col}")
    if data[["region_cluster", "track", "frame"]].isna().any().any() or data.duplicated(["track", "frame"]).any():
        raise ValueError("Missing or duplicated identities")
    if set(data.split) != {"calibration", "holdout"}:
        raise ValueError("Only frozen calibration/holdout splits permitted")
    if data.groupby("region_cluster").split.nunique().max() != 1:
        raise ValueError("Region leakage")
    if data.groupby("track").region_cluster.nunique().max() != 1:
        raise ValueError("Track crosses region clusters")
    if data.measurand.nunique() != 1 or data.measurand.iloc[0] != "single_spot_total":
        raise ValueError("Verified comparison requires total area of individual spots")
    train = data[data.split.eq("calibration") & data.calibration.astype(str).str.lower().eq("true")]
    test = data[data.split.eq("holdout")]
    if train.region_cluster.nunique() < 4 or test.region_cluster.nunique() < 2:
        raise ValueError("Insufficient independent clusters for even a pilot M2 fit")
    if train.S.nunique() < 2:
        raise ValueError("No structural variation in training data")
    results = []
    for (cluster, track), rows in test.groupby(["region_cluster", "track"]):
        for model in MODELS:
            r = evaluate(train, rows, model)
            results.append(dict(region_cluster=cluster, track=track, **r))
    return pd.DataFrame(results)


def self_test():
    d = pd.DataFrame({"A": [5, 10, 15, 20, 30, 40],
                      "mu": [.8, .91, .87, .96, .82, .93],
                      "S": [.2, .8, .4, .9, .3, .65],
                      "elapsed_days": np.arange(6, dtype=float)})
    expected = np.array([1.05, .02, -.04, .03])
    d["B"] = design(d, "M2") @ expected
    validate_numeric(d, True)
    np.testing.assert_allclose(fit(d, "M2")[0], expected, atol=1e-10)
    bad = d.assign(S=.5)
    try:
        fit(bad, "M2")
    except ValueError:
        pass
    else:
        raise AssertionError("Rank-deficient M2 accepted")
    rows = pd.concat([d.assign(region_cluster=i, track=f"t{i}", frame=np.arange(6),
                              split="calibration" if i < 4 else "holdout",
                              calibration=True, measurand="single_spot_total",
                              **dict.fromkeys(FLAGS, True)) for i in range(6)], ignore_index=True)
    result = verified(rows)
    assert len(result) == 6 and result[result.model.eq("M2")].mape_pct.max() < 1e-9
    leak = rows.copy()
    leak.loc[0, "split"] = "holdout"
    try:
        verified(leak)
    except ValueError as exc:
        assert "leakage" in str(exc)
    else:
        raise AssertionError("Leakage accepted")
    try:
        verified(rows.assign(morphology_verified=False))
    except ValueError:
        pass
    else:
        raise AssertionError("Unverified morphology accepted")
    print("Self-tests passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(__file__).parent / "docs" / "area_decay" / "pilot_input.csv")
    parser.add_argument("--output", type=Path, default=Path("results_area_models"))
    parser.add_argument("--verified", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    data = pd.read_csv(args.input)
    result = verified(data) if args.verified else pilot(data)
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "model_comparison.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
