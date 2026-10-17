import unittest

import numpy as np
import pandas as pd

from pipeline.modeling import CrossValidation, fit_ols, prediction_metrics, select_features


class ModelingTests(unittest.TestCase):
    def test_cached_cv_matches_manual_folds(self):
        from sklearn.linear_model import LinearRegression
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(40, 2)), columns=['a', 'b'])
        y = 3 * X['a'] + rng.normal(size=40)
        for metric in ['r2', 'mape']:
            evaluator = CrossValidation(X, y, metric)
            result = evaluator.evaluate(['a'])
            manual = []
            for train, test in evaluator.folds:
                model = LinearRegression().fit(X[['a']].iloc[train], y.iloc[train])
                manual.append(prediction_metrics(y.iloc[test], model.predict(X[['a']].iloc[test]))[metric])
            self.assertAlmostEqual(result['score'], np.mean(manual))
            self.assertIs(result, evaluator.evaluate(['a']))
            self.assertEqual(len(evaluator.cache), 1)

    def test_single_insignificant_feature_finishes(self):
        X = pd.DataFrame({'x': np.arange(40, dtype=float)})
        y = pd.Series(np.tile([1., -1., -1., 1.], 10))
        self.assertGreater(fit_ols(X, y).pvalues['x'], 0.05)
        selected, history, significant = select_features(X, y, CrossValidation(X, y))
        self.assertEqual(selected, ['x'])
        self.assertFalse(significant)
        self.assertEqual(len(history), 1)


if __name__ == '__main__':
    unittest.main()
