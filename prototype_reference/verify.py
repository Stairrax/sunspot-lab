import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "engine"))
from model import segment
from gradient import gradient, area
from geometry import weights

with np.load(root / "demo" / "patches.npz") as samples:
    for row in json.loads((root / "demo" / "metadata.json").read_text()):
        image = samples[row["key"]].astype(float)
        w = weights(row["header"], row["ix"], row["iy"])[1]
        anchor = row["anchor"]
        actual = {}
        for name, (mask, status) in zip("AB", segment(image, anchor)):
            assert status == "ok", (row["key"], name, status)
            actual[name] = w[mask].sum()
        contour, status = gradient(image, anchor)
        assert status == "ok", (row["key"], "G", status)
        actual["G"] = area(contour, w)
        for name, value in actual.items():
            assert np.isclose(value, row["expected"][name], atol=1e-8, rtol=0), (row["key"], name, value)
        print(row["key"], actual)
print("OK: 6 area values reproduced")
