from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import math
import unittest

from astropy.io import fits
import numpy as np
from PIL import Image
import httpx

from observations import ROOT, coefficients, local_observation, open_fits, render_preview, research
from science import BASE, METHODS, REFERENCE, engine_model, reconcile, segment
from server import app, get_analysis
from _test_fixtures import WithSyntheticReference, data_location, synthetic_fits

FULL = ROOT / "hmi_data/20230108_000000/hmi.ic_45s.2023.01.08_00_01_30_TAI.continuum.fits"


@unittest.skipUnless(all((REFERENCE / name).is_file() for name in ("demo/metadata.json", "demo/patches.npz")),
                     "Optional observed HMI fixture is absent")
class ObservedReferenceTests(unittest.TestCase):
    def test_six_reference_values_and_zero_based_coordinates(self):
        for key in ("demo-1", "demo-2"):
            obs = local_observation(key)
            row = obs.reference
            with self.subTest(key=key):
                result = get_analysis(obs, {"reference": True})
                self.assertEqual(result["origin"], [120, 120])
                self.assertAlmostEqual(result["disk_x"], row["ix"] + row["anchor"][1] - 50, places=10)
                self.assertAlmostEqual(result["disk_y"], row["iy"] + row["anchor"][0] - 50, places=10)
                self.assertAlmostEqual(result["position"]["mu"], row["mu"], places=10)
                for method, expected in row["expected"].items():
                    self.assertEqual(result["methods"][method]["status"], "ok")
                    self.assertAlmostEqual(result["methods"][method]["msh"], expected, delta=1e-8)
                    self.assertGreater(result["methods"][method]["px"], 0)

class ReferenceTests(WithSyntheticReference, unittest.TestCase):
    def test_reference_cutout_allows_manual_selection_in_fixed_context(self):
        obs = local_observation("demo-1")
        result = get_analysis(obs, {"x": 171, "y": 169, "spot": "manual"})
        self.assertEqual(result["origin"], [120, 120])
        self.assertEqual(result["methods"]["A"]["status"], "ok")
        self.assertIsNone(result["fraction"])

    def test_missing_geometry_and_early_context_refusal(self):
        obs = local_observation("demo-1")
        no_geometry = replace(obs, geometry=None)
        result = get_analysis(no_geometry, {"reference": True})
        self.assertIn("missing_geometry", result["warnings"])
        for method in result["methods"].values():
            self.assertIsNotNone(method["px"])
            self.assertIsNone(method["msh"])
        clipped = segment(obs.frame, 10, 10)
        for method in clipped["methods"].values():
            self.assertEqual(method["reason"], "clipped_context")
            self.assertIsNone(method["px"])

    def test_legacy_msh_at_disk_center_and_limb(self):
        obs = local_observation("demo-1")
        g = obs.geometry
        x, y = round(g.cx), round(g.cy)
        mu, weights = g.weights(x, y)
        self.assertAlmostEqual(weights[50, 50], 1e6 / (2 * math.pi * g.radius**2 * mu), delta=1e-10)
        with self.assertRaises(ValueError):
            g.weights(round(g.cx + g.radius), y)

    def test_ambiguous_and_clipped_components_are_refusals(self):
        # Minimal masks test the failure paths of the frozen component selector.
        mask = np.zeros((101, 101), dtype=bool)
        mask[49:52, 45:48] = True
        mask[49:52, 53:56] = True
        self.assertEqual(engine_model.select(mask, (50, 50))[1], "ambiguous")
        mask[:5, 48:53] = True
        self.assertEqual(engine_model.select(mask, (2, 50))[1], "clipped")
        self.assertEqual(engine_model.select(mask, (80, 80))[1], "not_found")

    def test_baseline_independent_from_preview_and_variants(self):
        obs = local_observation("demo-1")
        before = get_analysis(obs, {"reference": True})
        self.assertFalse(obs.frame.flags.writeable)
        preview = render_preview(obs.frame, True)
        with Image.open(BytesIO(preview)) as img:
            changed = img.point(lambda i: min(255, i * 1.8))
            self.assertNotEqual(img.tobytes(), changed.tobytes())
        after = get_analysis(obs, {"reference": True, "variants": [BASE, {"a": .14, "radius": 39}]})
        self.assertEqual(before["methods"], after["methods"])
        for key in ("A", "B"):
            self.assertEqual(after["variants"][0][key]["msh"], before["methods"][key]["msh"])
        self.assertEqual(after["variants"][1]["B"]["parameters"]["radius"], 39)

    def test_calibration(self):
        result, fraction = reconcile(27, .73, 24, 6, coefficients())
        self.assertEqual(fraction, .75)
        control = {
            "M0": 27 * 1.2,
            "M1": 27 * (.95 + .04 * math.log(27 / 20) + .08 * .27),
            "M2": 27 * (1.05 - .07 * math.log(27 / 20) + .11 * .27 + .18 * .75),
        }
        for key, expected in control.items():
            self.assertAlmostEqual(result[key], expected, delta=8e-9)
        self.assertIsNone(reconcile(27, .73, 5, 6, coefficients())[0]["M2"])

    def test_research_reads_audit(self):
        data = research()["metrics"]
        self.assertEqual([round(x["mae"], 3) for x in data],
                         [4.25])
        self.assertEqual([(x["n"], x["groups"]) for x in data], [(3, 2)])


class FitsTests(WithSyntheticReference, unittest.TestCase):
    def test_gzip_and_fits_tile_compression(self):
        obs = local_observation("demo-1")
        header = obs.header.copy()
        header["CRPIX1"] -= obs.offset[0]
        header["CRPIX2"] -= obs.offset[1]
        for storage in ("gzip", "tile"):
            with self.subTest(storage=storage):
                stream = BytesIO()
                if storage == "gzip":
                    fits.PrimaryHDU(obs.frame, header).writeto(stream)
                    stream = BytesIO(gzip.compress(stream.getvalue()))
                else:
                    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(
                        obs.frame, header=header, compression_type="GZIP_1", quantize_level=0)]).writeto(stream)
                    stream.seek(0)
                recovered = open_fits(stream, "frame.fits", "test", "reference")
                np.testing.assert_array_equal(recovered.frame, obs.frame)
                self.assertEqual(recovered.metadata()["time"], obs.metadata()["time"])
                self.assertAlmostEqual(recovered.geometry.cx, obs.geometry.cx - obs.offset[0], delta=1e-8)

    @unittest.skipUnless(FULL.is_file(), "Optional local full-disk HMI fixture is absent")
    def test_local_full_disk(self):
        source = open_fits(FULL, FULL.name, "local", FULL.name)
        self.assertEqual(source.frame.shape, (4096, 4096))
        self.assertEqual(source.metadata()["quality"], 0)
        self.assertEqual(source.metadata()["time"], "2023-01-08T00:00:45.000000Z")
        result = get_analysis(source, {"x": 1826, "y": 2460, "spot": "candidate-2"})
        self.assertEqual(result["origin"], [1776, 2410])
        self.assertTrue(all(result["methods"][m]["status"] == "ok" for m in METHODS))

    def test_plain_fits_without_headers(self):
        obs = local_observation("demo-1")
        stream = BytesIO()
        fits.PrimaryHDU(obs.frame).writeto(stream)
        stream.seek(0)
        recovered = open_fits(stream, "bare.fits", "test", "reference")
        self.assertIsNone(recovered.geometry)
        self.assertIsNone(recovered.metadata()["time"])


class ApiTests(WithSyntheticReference, unittest.IsolatedAsyncioTestCase):
    async def test_demo_api_export_payload_and_render_independence(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await client.get("/api/library")
            self.assertEqual(response.status_code, 200)
            self.assertIn("demo-2", {item["id"] for item in response.json()})
            before = await client.post("/api/frame/demo-2/analyze", json={"reference": True})
            preview = await client.get("/api/frame/demo-2/image?x=120&y=120")
            self.assertEqual(preview.headers["content-type"], "image/png")
            self.assertEqual(Image.open(BytesIO(preview.content)).size, (101, 101))
            after = await client.post("/api/frame/demo-2/analyze", json={"reference": True, "contrast": 2})
            self.assertEqual(before.json(), after.json())
            required = {"observation", "spot", "version", "geometry", "methods", "coefficients"}
            self.assertTrue(required.issubset(after.json()))
            self.assertIn("reference_source_conflict", after.json()["warnings"])

    async def test_actual_upload_endpoint(self):
        original = local_observation("demo-1")
        stream = BytesIO()
        fits.PrimaryHDU(original.frame).writeto(stream)
        data = gzip.compress(stream.getvalue())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await client.post("/api/upload?name=spot.fits.gz", content=data)
            self.assertEqual(response.status_code, 201, response.text)
            identifier = response.json()["id"]
            metadata = (await client.get(f"/api/frame/{identifier}")).json()
            self.assertEqual(metadata["width"], 341)
            analyzed = await client.post(f"/api/frame/{identifier}/analyze", json={"x": 170, "y": 170})
            self.assertEqual(analyzed.status_code, 200)
            result = analyzed.json()
            self.assertEqual(result["methods"]["A"]["status"], "ok")
            self.assertIsNone(result["methods"]["A"]["msh"])


class CodeOnlyApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_install_can_upload_analyze_and_render_without_calibration(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(data_location(root))
        with BytesIO() as stream:
            synthetic_fits().writeto(stream)
            image = stream.getvalue()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                    base_url="http://localhost") as client:
            self.assertEqual((await client.get("/api/library")).json(), [])
            report = await client.get("/api/research")
            self.assertEqual(report.status_code, 200)
            self.assertEqual(report.json()["available"], False)
            self.assertEqual((await client.get("/api/frame/demo-1")).status_code, 404)
            upload = await client.post("/api/upload?name=synthetic.fits", content=image)
            self.assertEqual(upload.status_code, 201, upload.text)
            identifier = upload.json()["observation_id"]
            analyzed = await client.post(f"/api/frame/{identifier}/analyze",
                                         json={"x": 170, "y": 170, "total": 12, "umbra": 5})
            self.assertEqual(analyzed.status_code, 200, analyzed.text)
            result = analyzed.json()
            self.assertTrue(all(result["methods"][method]["msh"] > 0 for method in METHODS))
            self.assertEqual(result["models"], {key: None for key in ("M0", "M1", "M2")})
            self.assertEqual(set(result["model_reasons"].values()), {"model_coefficients_unavailable"})
            self.assertIsNone(result["calibration"])
            self.assertEqual((await client.get(f"/api/frame/{identifier}/image")).status_code, 200)


if __name__ == "__main__":
    unittest.main()
