import argparse
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np


OLD = 'def weights(h, ix, iy, half=50):\n    y,x=np.mgrid[-half:half+1,-half:half+1]\n    dx=x+ix+1-h["crpix1"]\n    dy=y+iy+1-h["crpix2"]\n    sx,sy,alpha=np.deg2rad(np.array([h["cdelt1"],h["cdelt2"],h["rsun_obs"]])/3600)\n    if not (0<alpha<np.pi/2 and abs(sx*sy)>0):\n        raise ValueError("Invalid image scale or radius")\n    r2=(sx*dx)**2+(sy*dy)**2\n    q=np.sin(alpha)\n    c=1/np.sqrt(1+r2)\n    u=1-r2*c*c/q**2\n    if np.any(u<=0):\n        raise ValueError("Patch crosses limb")\n    mu=np.sqrt(u)\n    distance=c-q*mu\n    perspective=1e6/(2*np.pi)*abs(sx*sy)*c**3*(distance/q)**2/mu\n    legacy_mu=np.sqrt(1-r2/alpha**2)\n    legacy=1e6/(2*np.pi)*abs(sx*sy)/alpha**2/legacy_mu\n    return legacy_mu,legacy,perspective'

NEW = 'def weights(h, ix, iy, half=50):\n    values = np.asarray([h["crpix1"], h["crpix2"], h["cdelt1"],\n                         h["cdelt2"], h["rsun_obs"], ix, iy], dtype=float)\n    if not np.isfinite(values).all():\n        raise ValueError("Invalid image geometry: non-finite metadata or position")\n\n    try:\n        with np.errstate(over="raise", divide="raise", invalid="raise"):\n            y,x=np.mgrid[-half:half+1,-half:half+1]\n            dx=x+ix+1-h["crpix1"]\n            dy=y+iy+1-h["crpix2"]\n            sx,sy,alpha=np.deg2rad(np.array([h["cdelt1"],h["cdelt2"],h["rsun_obs"]])/3600)\n            if not (0<alpha<np.pi/2 and abs(sx*sy)>0):\n                raise ValueError("Invalid image scale or radius")\n            r2=(sx*dx)**2+(sy*dy)**2\n            q=np.sin(alpha)\n            c=1/np.sqrt(1+r2)\n            u=1-r2*c*c/q**2\n            legacy_u=1-r2/alpha**2\n            if (not np.isfinite(u).all() or not np.isfinite(legacy_u).all()\n                    or np.any(u<=0) or np.any(legacy_u<=0)):\n                raise ValueError("Patch crosses limb")\n            mu=np.sqrt(u)\n            distance=c-q*mu\n            perspective=1e6/(2*np.pi)*abs(sx*sy)*c**3*(distance/q)**2/mu\n            legacy_mu=np.sqrt(legacy_u)\n            legacy=1e6/(2*np.pi)*abs(sx*sy)/alpha**2/legacy_mu\n    except FloatingPointError as exc:\n        raise ValueError("Invalid image geometry: numerical error") from exc\n\n    if any(not np.isfinite(a).all() or np.any(a<=0)\n           for a in (legacy_mu, legacy, perspective)):\n        raise ValueError("Invalid image geometry: invalid area weights")\n    return legacy_mu,legacy,perspective'


def check(old_source, new_source):
    old_ns = {}
    new_ns = {}
    exec(old_source, old_ns)
    exec(new_source, new_ns)
    original = old_ns["weights"]
    guarded = new_ns["weights"]
    h = dict(crpix1=1., crpix2=1., cdelt1=960., cdelt2=960., rsun_obs=960.)
    alpha = np.deg2rad(h["rsun_obs"]/3600)
    ring = (1 + np.tan(alpha)/alpha)/2
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for x, y, half, scale in [(0, 0, 0, 960), (0.95, 0, 0, 960),
                                   (0, 0, 50, 0.504), (500, -400, 50, 0.504)]:
            header = dict(h, cdelt1=scale, cdelt2=scale)
            for before, after in zip(original(header,x,y,half), guarded(header,x,y,half)):
                np.testing.assert_array_equal(before, after)
        bad = [(h, 1, 0), (h, ring, 0), (h, 1.01, 0),
               (h, np.nan, 0), (h, 0, np.inf),
               (dict(h, crpix1=np.nan), 0, 0),
               (dict(h, crpix2=np.inf), 0, 0),
               (dict(h, cdelt1=np.nan), 0, 0),
               (dict(h, cdelt2=0), 0, 0),
               (dict(h, rsun_obs=np.inf), 0, 0),
               (dict(h, rsun_obs=0), 0, 0)]
        for header, x, y in bad:
            try:
                guarded(header, x, y, 0)
            except ValueError:
                pass
            else:
                raise AssertionError((header, x, y))
    print("OK: 4 unchanged geometries; 11 invalid cases rejected without warnings")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, default=Path(__file__).resolve().parent / "prototype_reference" / "engine" / "geometry.py")
    args = parser.parse_args()
    target = args.target
    source = target.read_text(encoding="utf-8")
    if NEW in source and OLD not in source:
        check(source.replace(NEW, OLD, 1), source)
        print("Already updated:", target)
        return
    if source.count(OLD) != 1:
        raise SystemExit("Unexpected geometry.py version; nothing changed. Ask Codex to inspect it.")
    updated = source.replace(OLD, NEW, 1)
    check(source, updated)
    backup = target.with_name(target.name + ".pre_limb_guard")
    if backup.exists() and backup.read_text(encoding="utf-8") != source:
        raise SystemExit("Existing backup differs; nothing changed.")
    if not backup.exists():
        backup.write_bytes(target.read_bytes())
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     dir=target.parent, delete=False) as temp:
        temp.write(updated)
        name = temp.name
    try:
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)
    print("Updated:", target)
    print("Backup:", backup)


if __name__ == "__main__":
    main()
