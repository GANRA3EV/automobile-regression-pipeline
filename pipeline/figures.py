from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save_figures(model, coefficients, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams['font.family'] = 'Times New Roman'
    paths = []

    def save(name):
        path = directory / name
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches='tight')
        plt.close()
        paths.append(path)

    plt.figure(figsize=(8, 5))
    plt.scatter(model.fittedvalues, model.resid, s=15)
    plt.axhline(0, linestyle='--', color='gray')
    plt.xlabel('Расчётная цена, тыс. долларов')
    plt.ylabel('Остатки, тыс. долларов')
    save('residuals.png')
    features = coefficients.loc[~coefficients['is_const']].sort_values('coef')
    plt.figure(figsize=(10, max(5, len(features) * 0.32)))
    beta = features['coef'].to_numpy()
    errors = np.vstack([beta - features['ci_low'], features['ci_high'] - beta])
    plt.errorbar(beta, np.arange(len(features)), xerr=errors, fmt='o')
    plt.yticks(np.arange(len(features)), features['term'])
    plt.axvline(0, linestyle='--', color='gray')
    plt.xlabel('Коэффициент и 95% доверительный интервал')
    save('coefficients.png')
    for column, label, name in [('standardized_coef', 'Стандартизованный коэффициент', 'standardized.png'),
                                 ('VIF', 'VIF', 'vif.png')]:
        ordered = features.sort_values(column)
        plt.figure(figsize=(10, max(5, len(ordered) * 0.32)))
        plt.barh(ordered['term'], ordered[column])
        plt.xlabel(label)
        save(name)
    return paths
