import unittest

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None


@unittest.skipIf(pd is None, 'Install requirements_hmi.txt for HMI diagnostic tests')
class FebruaryMarchDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from feb_mar_diagnostics import TABLES

        cls.np = np
        cls.tables = TABLES
        cls.metadata = pd.read_csv(TABLES/'feb_mar_fits_verified.csv')
        cls.matches = pd.read_csv(TABLES/'mar_neighbor_matches.csv')

    def check_table(self, actual, filename):
        expected = pd.read_csv(self.tables/filename)
        self.assertEqual(list(actual.columns), list(expected.columns))
        self.assertEqual(len(actual), len(expected))
        for column in expected.columns:
            if pd.api.types.is_numeric_dtype(expected[column]):
                self.np.testing.assert_allclose(actual[column], expected[column],
                                                rtol=1e-6, atol=1e-8, equal_nan=True)
            elif column == 'amplitudes':
                for a, b in zip(actual[column], expected[column]):
                    self.np.testing.assert_allclose([float(x) for x in a.split(';')],
                                                    [float(x) for x in b.split(';')],
                                                    rtol=1e-6, atol=1e-8)
            else:
                self.assertEqual(actual[column].tolist(), expected[column].tolist())

    def test_solar_coordinates(self):
        from feb_mar_diagnostics import sphere, project

        tracks = pd.read_csv(self.tables/'feb_mar_provisional_tracks.csv')
        meta = self.metadata.set_index(['month', 'frame'])
        self.assertEqual(len(meta), 26)
        self.assertTrue(meta.sha256.is_unique)
        self.assertEqual(len(tracks), 66)
        for row in tracks.itertuples():
            header = meta.loc[row.month, row.frame]
            recovered = project(*sphere(row.x_px, row.y_px, header), header)
            self.np.testing.assert_allclose(recovered, [row.x_px, row.y_px], rtol=0, atol=1e-6)

    def test_geometry_controls(self):
        from run_mar_geometry_control import analyze

        sensitivity, holdout = analyze(self.metadata, self.matches)
        self.check_table(sensitivity, 'mar_geometry_sensitivity.csv')
        self.check_table(holdout, 'mar_geometry_holdout.csv')

    def test_neighbor_controls(self):
        from run_mar_neighbor_control import summarize

        self.assertEqual(len(self.matches), 273)
        accepted = (~self.matches.edge & (self.matches['corr'] >= .70)
                    & (self.matches.margin >= .05))
        self.assertEqual(accepted.tolist(), self.matches.accepted.tolist())
        summary, residuals, paired, translations = summarize(self.metadata, self.matches)
        self.check_table(summary, 'mar_neighbor_summary.csv')
        self.check_table(residuals, 'mar_neighbor_residuals.csv')
        self.assertEqual(len(paired), 4)
        self.assertTrue((translations.y_after > translations.y_before).all())

    def test_mar5_polynomial_models(self):
        from feb_mar_diagnostics import fit_polynomial

        track = pd.read_csv(self.tables/'mar5_morphology_diagnostic.csv').sort_values('frame')
        t = (track.frame.to_numpy()-7)/6
        results = [fit_polynomial(t, track.darkness_lon_deg.to_numpy(), degree)
                   for degree in (1, 2, 3)]
        self.np.testing.assert_allclose([r[2] for r in results],
                                       [0.01460680, 0.00531557, 0.00466184], atol=1e-8)
        self.np.testing.assert_allclose([r[3] for r in results],
                                       [0.01874042, 0.00700844, 0.00738479], atol=1e-8)

    def test_segmentation_rejections(self):
        from run_feb_mar_replay import measure

        image = self.np.ones((20, 20))
        image[3:7, 3:7] = .4
        result, status = measure(image, .65)
        self.assertEqual(status, 'ok')
        self.assertEqual(result[0], 16)
        image[11:15, 11:15] = .4
        self.assertEqual(measure(image, .65)[1], 'component_count')
        image[:] = 1
        image[:4, :4] = .4
        self.assertEqual(measure(image, .65)[1], 'boundary')


if __name__ == '__main__':
    unittest.main()
