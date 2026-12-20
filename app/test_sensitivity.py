from io import BytesIO
from unittest.mock import patch
import unittest

from astropy.io import fits
import httpx
import numpy as np

from observations import coefficients, local_observation, open_fits
from science import BASE, engine_geometry, reconcile
from server import app
from _test_fixtures import WithSyntheticReference


class GeometryBoundaryTests(WithSyntheticReference, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.header = dict(crpix1=1., crpix2=1., cdelt1=1., cdelt2=1., rsun_obs=1000.)

    def test_tangent_window_and_points_on_each_side(self):
        # The far corner of this 101² window is (800, 600).
        for delta in (0., 1e-8):
            with self.subTest(delta=delta):
                with self.assertRaises(engine_geometry.GeometryError) as error:
                    engine_geometry.weights(self.header, 750 + delta, 550)
                self.assertEqual(error.exception.code, "limb_window")
        good = engine_geometry.weights(self.header, 750 - 1e-8, 550)
        self.assertTrue(all(np.isfinite(a).all() and (a > 0).all() for a in good))
        mu, legacy, _ = good
        self.assertAlmostEqual(legacy.min(), (1e6 / (2 * np.pi * 1000**2) / mu).min(), delta=1e-12)

    def test_rejects_last_roundoff_step_and_accepts_resolved_points(self):
        for x in (1000., np.nextafter(1000., 0.), np.nextafter(1000., np.inf)):
            with self.subTest(x=x):
                with self.assertRaises(engine_geometry.GeometryError) as error:
                    engine_geometry.weights(self.header, x, 0, half=0)
                self.assertEqual(error.exception.code, "limb_window")
        mu, legacy, perspective = engine_geometry.weights(self.header, 1000 - 1e-8, 0, half=0)
        self.assertLess(mu.item(), 1e-5)
        self.assertGreater(legacy.item(), perspective.item())
        self.assertGreater(legacy.item(), 1e4)

    def test_metadata_position_and_arithmetic_fail_differently(self):
        rows = [
            (self.header | {"cdelt1": np.nan}, 0, "invalid_geometry"),
            (self.header | {"cdelt1": 0.}, 0, "invalid_geometry"),
            (self.header, np.inf, "invalid_coordinates"),
            (self.header, 1e308, "geometry_numerical"),
        ]
        for header, x, code in rows:
            with self.subTest(code=code):
                with self.assertRaises(engine_geometry.GeometryError) as error:
                    engine_geometry.weights(header, x, 0)
                self.assertEqual(error.exception.code, code)

    def test_load_invalid_wcs_and_keep_image(self):
        o = local_observation("demo-1")
        header = o.header.copy()
        header["RSUN_OBS"] = -1.
        fits_data = BytesIO()
        fits.PrimaryHDU(o.frame, header).writeto(fits_data)
        fits_data.seek(0)
        frame = open_fits(fits_data, "frame.fits", "test", "test")
        self.assertIsNone(frame.geometry)
        self.assertEqual(frame.geometry_issue, "invalid_geometry")
        np.testing.assert_array_equal(frame.frame, o.frame)


class SensitivityApiTests(WithSyntheticReference, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost")
        await self.client.__aenter__()

    async def asyncTearDown(self):
        await self.client.__aexit__(None, None, None)

    async def test_invalid_nonfinite_and_non_numeric_settings(self):
        for payload, code, field in [
            ('{"reference":true,"disagreement_msh":"bad"}', "invalid_threshold", "disagreement_msh"),
            ('{"reference":true,"disagreement_msh":NaN}', "invalid_threshold", "disagreement_msh"),
            ('{"reference":true,"disagreement_msh":-0.1}', "invalid_threshold", "disagreement_msh"),
            ('{"reference":true,"variants":[{"g_sigma":Infinity}]}', "invalid_variants", "variants.1.g_sigma"),
            ('{"reference":true,"variants":[{"radius":45.7}]}', "invalid_variants", "variants.1.radius"),
            ('{"reference":true,"variants":[{"radius":61}]}', "invalid_variants", "variants.1.radius"),
            ('{"reference":true,"variants":[{"g_slope_min":0}]}', "invalid_variants", "variants.1.g_slope_min"),
            ('{"reference":true,"variants":[{"b":true}]}', "invalid_variants", "variants.1.b"),
            ('{"x":1e309,"y":160}', "invalid_coordinates", "x"),
            ('{"x":160,"y":160,"total":12,"umbra":20}', "invalid_catalogue", "umbra"),
            ('[1]', "invalid_input", "body"),
        ]:
            with self.subTest(payload=payload):
                response = await self.client.post("/api/frame/demo-1/analyze", content=payload,
                                                  headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(response.json(), {"detail": code, "field": field})

    async def test_propagates_geom_reason_and_does_not_reuse_mu(self):
        for code in ("limb_window", "invalid_geometry", "geometry_numerical"):
            with self.subTest(code=code):
                error = engine_geometry.GeometryError(code, "diagnostic failure")
                with patch.object(engine_geometry, "weights", side_effect=error):
                    response = await self.client.post("/api/frame/demo-1/analyze", json={"reference": True})
                self.assertEqual(response.status_code, 200, response.text)
                row = response.json()
                self.assertIn(code, row["warnings"])
                self.assertEqual(row["area_reason"], code)
                self.assertIsNone(row["position"]["mu"])
                self.assertTrue(all(item["px"] > 0 and item["msh"] is None
                                    for item in row["methods"].values()))
                self.assertEqual(row["model_reasons"]["M2"], code)

    async def test_one_setting_reaches_all_methods_and_models_in_both_frames(self):
        custom = {"a": .14, "b": .18, "radius": 39, "sigma": .9, "g_sigma": 1.3}
        outputs = []
        for key in ("demo-1", "demo-2"):
            response = await self.client.post(f"/api/frame/{key}/analyze",
                                              json={"reference": True, "variants": [BASE, custom]})
            self.assertEqual(response.status_code, 200, response.text)
            row = response.json()
            baseline, trial = row["variants"]
            self.assertEqual(baseline["settings"], BASE)
            for name in "ABG":
                self.assertEqual(row["methods"][name]["msh"], baseline[name]["msh"])
            self.assertEqual(row["models"], baseline["models"])
            self.assertEqual(trial["settings"], BASE | custom)
            self.assertEqual(trial["G"]["parameters"]["sigma"], 1.3)
            self.assertNotEqual(trial["G"]["px"], baseline["G"]["px"])
            expected, _ = reconcile(trial["A"]["msh"], row["position"]["mu"],
                                    None, None, coefficients(), row["fraction"])
            self.assertEqual(trial["models"], expected)
            outputs.append(row)
        self.assertEqual(outputs[0]["variants"][1]["settings"], outputs[1]["variants"][1]["settings"])
        dt = outputs[1]["observation"]["tai_day"] - outputs[0]["observation"]["tai_day"]
        self.assertAlmostEqual(dt, 21.2 / 24, delta=1e-12)

    async def test_models_keep_missing_s_reason_for_trials(self):
        response = await self.client.post("/api/frame/demo-1/analyze",
                                          json={"x": 170, "y": 170, "variants": [{}]})
        row = response.json()["variants"][0]
        self.assertIsNotNone(row["models"]["M1"])
        self.assertIsNone(row["models"]["M2"])
        self.assertEqual(row["model_reasons"]["M2"], "model_requires_s")

    async def test_observation_catalogue_and_user_label_are_independent(self):
        path = "/api/frame/demo-1"
        metadata = (await self.client.get(path)).json()
        self.assertEqual(metadata["observation_id"], "demo-1")
        reference = (await self.client.post(path + "/analyze", json={"reference": True})).json()
        self.assertEqual(reference["observation_id"], "demo-1")
        self.assertEqual(reference["catalog_id"], metadata["reference_spot"]["catalog_id"])
        self.assertEqual(reference["spot_catalog"], metadata["reference_spot"]["key"])
        self.assertNotIn("track_id", reference)
        manual = (await self.client.post(path + "/analyze",
                                         json={"x": 170, "y": 170, "spot": "label", "catalog_id": "00205-01"})).json()
        self.assertEqual(manual["observation_id"], "demo-1")
        self.assertEqual(manual["catalog_id"], "00205-01")
        self.assertEqual(manual["source_spot_id"], "00205-01")
        self.assertEqual(manual["spot"], "label")
