import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


def prediction_metrics(y, prediction):
    return {
        'r2': float(r2_score(y, prediction)),
        'rmse': float(np.sqrt(mean_squared_error(y, prediction))),
        'mae': float(mean_absolute_error(y, prediction)),
        'mape': float(np.mean(np.abs((np.asarray(y) - prediction) / np.clip(np.abs(y), 1e-8, None))) * 100),
    }


def fit_ols(X, y):
    return sm.OLS(y, sm.add_constant(X)).fit()


class CrossValidation:
    def __init__(self, X, y, metric='r2', n_splits=5, random_state=42):
        if metric not in ('r2', 'mape'):
            raise ValueError('Метрика должна быть r2 или mape')
        if not 2 <= n_splits <= len(y) // 2:
            raise ValueError('Для каждого разбиения нужны хотя бы два наблюдения')
        self.X, self.y, self.metric = X, y, metric
        self.folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(X))
        self.cache = {}

    def evaluate(self, features):
        key = tuple(features)
        if key not in self.cache:
            X = self.X[list(features)]
            rows = []
            for fold, (train, test) in enumerate(self.folds, 1):
                model = LinearRegression().fit(X.iloc[train], self.y.iloc[train])
                rows.append({'fold': fold, **prediction_metrics(self.y.iloc[test], model.predict(X.iloc[test]))})
            table = pd.DataFrame(rows)
            self.cache[key] = {'score': float(table[self.metric].mean()),
                               'rmse': float(table['rmse'].mean()), 'folds': table}
        return self.cache[key]

    def better(self, score, previous):
        return previous is None or (score > previous if self.metric == 'r2' else score < previous)


def select_features(X, y, evaluator, threshold=0.05):
    current = list(X.columns)
    best, best_score = None, None
    history = []
    while current:
        pvalues = fit_ols(X[current], y).pvalues.drop('const', errors='ignore')
        score = evaluator.evaluate(current)['score']
        max_p = pvalues.max() if len(pvalues) else 0
        history.append({'step': len(history) + 1, 'features_count': len(current),
                        'max_p': float(max_p), 'cv_score': score, 'features': ';'.join(current)})
        if max_p <= threshold:
            if evaluator.better(score, best_score):
                best, best_score = current.copy(), score
            improved = False
            for candidate in current:
                trial = [f for f in current if f != candidate]
                if not trial:
                    continue
                trial_p = fit_ols(X[trial], y).pvalues.drop('const', errors='ignore')
                if trial_p.empty or trial_p.max() > threshold:
                    continue
                trial_score = evaluator.evaluate(trial)['score']
                if evaluator.better(trial_score, best_score):
                    best, best_score, current = trial.copy(), trial_score, trial
                    improved = True
                    break
            if not improved:
                break
        else:
            candidate_best, candidate_score = None, None
            for candidate in pvalues.index[pvalues > threshold]:
                trial = [f for f in current if f != candidate]
                if not trial:
                    continue
                trial_score = evaluator.evaluate(trial)['score']
                if evaluator.better(trial_score, candidate_score):
                    candidate_best, candidate_score = candidate, trial_score
            if candidate_best is None:
                break
            current.remove(candidate_best)
    selected = best if best is not None else current
    if not selected:
        raise ValueError('Нет признаков для регрессии')
    return selected, pd.DataFrame(history), best is not None
