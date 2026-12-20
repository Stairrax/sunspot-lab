from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import RLock
from urllib.parse import urlsplit
from uuid import uuid4
import argparse
import logging
import webbrowser

from astropy.io.fits import VerifyError
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool
import uvicorn

from observations import (
    coefficients, local_observation, open_fits, reference_spot,
    render_preview, research, source_list, SUFFIXES,
)
from science import BASE, LIMITS, MAX_VARIANTS, VERSION, InputError, reconcile, requested_number, segment, validate_variants

STATIC = Path(__file__).resolve().parent
LIMIT = 160 * 1024**2
UPLOADS = {}
UPLOAD_DIR = TemporaryDirectory(prefix="sunspot-lab-")
LOCK = RLock()
STATIC_FILES = {"index.html", "style.css", "ui.js", "series.js", "viewer.js", "strings.js", "sensitivity.js", "tracking.js"}
app = FastAPI(title="Sunspot Lab", version=VERSION)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.middleware("http")
async def local_requests(request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail": "invalid_origin"}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(InputError)
async def input_error(_, error):
    return JSONResponse({"detail": error.code, "field": error.field}, status_code=422)


@app.exception_handler(RequestValidationError)
async def request_error(_, error):
    field = ".".join(str(part) for part in error.errors()[0]["loc"])
    return JSONResponse({"detail": "invalid_input", "field": field}, status_code=422)


@app.exception_handler(OSError)
@app.exception_handler(VerifyError)
@app.exception_handler(EOFError)
async def invalid_data(_, error):
    logging.info("Failed to read input: %s", error)
    return JSONResponse({"detail": "invalid_data"}, status_code=422)


@app.exception_handler(ValueError)
async def unexpected_value(_, error):
    logging.error("Unexpected calculation error", exc_info=error)
    return JSONResponse({"detail": "requestError"}, status_code=500)


@lru_cache(maxsize=3)
def uploaded(key):
    with LOCK:
        name, path = UPLOADS[key]
        return open_fits(path, name, "upload", name)


def observation(key):
    try:
        if key.startswith("upload-"):
            return uploaded(key)
        with LOCK:
            return local_observation(key)
    except KeyError:
        raise HTTPException(404, "data_unavailable") from None


def analysis_input(obs, payload):
    trials = validate_variants(payload.get("variants", []))
    threshold = requested_number(payload.get("disagreement_msh"), "invalid_threshold",
                                 "disagreement_msh", optional=True)
    if threshold is not None and threshold <= 0:
        raise InputError("invalid_threshold", "disagreement_msh")
    flag = payload.get("reference", False)
    if not isinstance(flag, bool):
        raise InputError("invalid_input", "reference")
    demo = reference_spot(obs) if flag else None
    if flag and not demo:
        raise InputError("invalid_input", "reference")

    x, y = (requested_number(payload.get(key), "invalid_coordinates", key, optional=bool(demo))
            for key in ("x", "y"))
    total = requested_number(payload.get("total"), "invalid_catalogue", "total", optional=True)
    umbra = requested_number(payload.get("umbra"), "invalid_catalogue", "umbra", optional=True)
    if total is not None and total <= 0:
        raise InputError("invalid_catalogue", "total")
    if umbra is not None and (umbra < 0 or (total is not None and umbra > total)):
        raise InputError("invalid_catalogue", "umbra")
    ident = payload.get("spot", "")
    if not isinstance(ident, str):
        raise InputError("invalid_input", "spot")
    if demo:
        x, y, ident = demo["x"], demo["y"], demo["spot"]
        total, umbra = obs.reference["catalog_msh"], None
    fraction = obs.reference["S"] if demo else None
    catalog_id = demo["catalog_id"] if demo else payload.get("catalog_id")
    if catalog_id is not None and (not isinstance(catalog_id, str)
                                  or not catalog_id.strip() or len(catalog_id) > 100):
        raise InputError("invalid_input", "catalog_id")
    return (x, y, ident.strip()[:100] or "spot-1", total, umbra, fraction,
            demo, threshold, trials, catalog_id)


def model_values(result, total, umbra, fraction):
    a = result["methods"]["A"]
    area = a["msh"]
    mu = result["position"]["mu"]
    calibration = coefficients()
    calculated, fraction = reconcile(area, mu, total, umbra, calibration, fraction)
    models = {key: calculated.get(key) for key in ("M0", "M1", "M2")}
    reasons = {}
    for key, value in models.items():
        if value is not None:
            reasons[key] = None
        elif area is None:
            reasons[key] = a["reason"] or result["area_reason"] or "model_requires_area"
        elif area <= 0:
            reasons[key] = "model_requires_area"
        elif key not in calibration:
            reasons[key] = "model_coefficients_unavailable"
        elif key == "M2" and fraction is None:
            reasons[key] = "model_requires_s"
        else:
            reasons[key] = "model_requires_mu"
    return models, fraction, reasons


def get_analysis(obs, payload):
    x, y, ident, total, umbra, fraction, demo, threshold, trials, catalog_id = analysis_input(obs, payload)
    window = (170, 170) if obs.reference else None
    result = segment(obs.frame, x, y, obs.geometry, obs.offset, window=window,
                     geometry_issue=obs.geometry_issue, geometry_detail=obs.geometry_detail)
    models, fraction, model_reasons = model_values(result, total, umbra, fraction)
    warnings = []
    meta = obs.metadata()
    if result["area_reason"]:
        warnings.append(result["area_reason"])
    if meta["quality"] is None:
        warnings.append("missing_quality")
    elif meta["quality"] != 0:
        warnings.append("quality_nonzero")
    if not meta["time"]:
        warnings.append("missing_time")
    if result["neighbours"]:
        warnings.append("neighbours")
    if meta["reference_source"] and meta["reference_source"] != "SDO/HMI":
        warnings.append("reference_source_conflict")
    if not meta["source"] or "HMI" not in (str(meta["source"]) + str(meta["header"].get("INSTRUME", ""))).upper():
        warnings.append("unverified_source")

    values = [method["msh"] for method in result["methods"].values() if method["msh"] is not None]
    spread = max(values) - min(values) if len(values) >= 2 else None
    if spread is not None and threshold is not None and spread >= threshold:
        warnings.append("user_disagreement")
    result.update(observation=meta, spot=ident, version=VERSION, calibration="2023/r45/t0.16" if coefficients() else None,
                  coefficients=coefficients(), spot_catalog=demo["key"] if demo else None,
                  catalog_id=catalog_id, source_spot_id=demo["source_spot_id"] if demo else catalog_id,
                  source_record_id=demo["key"] if demo else None,
                  catalog_record_id=demo["key"] if demo and catalog_id is not None else None,
                  fraction=fraction, models=models, model_reasons=model_reasons, settings=BASE,
                  settings_limits=LIMITS, max_variants=MAX_VARIANTS, disagreement_msh=spread,
                  disagreement_threshold_msh=threshold, catalog_msh=total if total is not None and total > 0 else None,
                  umbra_msh=umbra if umbra is not None and umbra >= 0 else None, warnings=warnings)

    result["variants"] = []
    for params in trials:
        trial = segment(obs.frame, x, y, obs.geometry, obs.offset, params, window,
                        obs.geometry_issue, obs.geometry_detail)
        values, _, reasons = model_values(trial, total, umbra, fraction)
        methods = {key: {k: v for k, v in method.items() if k != "contours"}
                   for key, method in trial["methods"].items()}
        result["variants"].append({**methods, "settings": params, "models": values,
                                   "model_reasons": reasons, "area_reason": trial["area_reason"],
                                   "area_reason_detail": trial["area_reason_detail"]})
    return result


@app.get("/api/library")
def library():
    return source_list()


@app.get("/api/research")
def research_tables():
    return research()


@app.get("/api/frame/{key}")
def frame_metadata(key: str):
    obs = observation(key)
    return obs.metadata() | {"id": key, "observation_id": key, "reference_spot": reference_spot(obs)}


@app.get("/api/frame/{key}/image")
def frame_image(key: str, x: int | None = None, y: int | None = None):
    obs = observation(key)
    frame = obs.frame
    patch = x is not None and y is not None
    if patch:
        if not (0 <= x and 0 <= y and x + 101 <= frame.shape[1] and y + 101 <= frame.shape[0]):
            raise InputError("clipped_context", "x/y")
        frame = frame[y:y + 101, x:x + 101]
    return Response(render_preview(frame, patch or obs.dataset == "reference"), media_type="image/png")


@app.post("/api/frame/{key}/analyze")
def frame_analysis(key: str, payload: dict = Body(...)):
    result = get_analysis(observation(key), payload)
    result["observation_id"] = key
    return result


@app.post("/api/upload", status_code=201)
async def upload(request: Request, name: str):
    name = Path(name.replace("\\", "/")).name
    if not name.lower().endswith(SUFFIXES):
        raise InputError("fits_extension", "name")
    if int(request.headers.get("content-length", 0)) > LIMIT:
        raise InputError("upload_size")
    stream = NamedTemporaryFile(dir=UPLOAD_DIR.name, delete=False)
    path = Path(stream.name)
    try:
        size = 0
        async for part in request.stream():
            size += len(part)
            if size > LIMIT:
                raise InputError("upload_size")
            stream.write(part)
        stream.close()
        obs = await run_in_threadpool(open_fits, path, name, "upload", name)
        key = "upload-" + uuid4().hex
        with LOCK:
            UPLOADS[key] = (name, path)
        return obs.metadata() | {"id": key, "observation_id": key, "reference_spot": None}
    except BaseException:
        stream.close()
        path.unlink(missing_ok=True)
        raise


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/{path}")
def assets(path: str):
    if path not in STATIC_FILES:
        raise HTTPException(404)
    return FileResponse(STATIC / path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if args.open:
        from threading import Timer
        timer = Timer(1, webbrowser.open, args=(f"http://127.0.0.1:{args.port}",))
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
