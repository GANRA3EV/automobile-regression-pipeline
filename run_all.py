import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from pipeline.diagnostics import diagnose
from pipeline.figures import save_figures
from pipeline.modeling import CrossValidation, fit_ols, prediction_metrics, select_features
from pipeline.preparation import prepare_data
from pipeline.reporting import model_tables


def run_pipeline(data_path, output_dir, metric='r2', n_splits=5, random_state=42, threshold=0.05):
    data_path, output_dir = Path(data_path), Path(output_dir)
    if not data_path.is_file():
        raise FileNotFoundError(f'Файл данных не найден: {data_path}')
    if not 0 < threshold < 1:
        raise ValueError('Порог p-значения должен находиться между 0 и 1')
    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(data_path, na_values=['?', 'NA', 'N/A', 'na', 'null', 'None', ''])
    overview = diagnose(data, output_dir / 'diagnostics.xlsx')
    print(f"Диагностика: {overview['rows']} строк, {overview['columns']} столбцов", flush=True)
    X, y = prepare_data(data)
    if X.empty or not np.isfinite(X.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
        raise ValueError('После подготовки остались пустые или неконечные данные')
    with pd.ExcelWriter(output_dir / 'prepared.xlsx') as writer:
        X.to_excel(writer, sheet_name='X', index=False)
        y.to_frame().to_excel(writer, sheet_name='y', index=False)
    evaluator = CrossValidation(X, y, metric, n_splits, random_state)
    selected, history, significant = select_features(X, y, evaluator, threshold)
    history.to_excel(output_dir / 'selection.xlsx', index=False)
    selected_data = X[selected]
    final = fit_ols(selected_data, y)
    cv = evaluator.evaluate(selected)
    coefficients, model = model_tables(
        final, selected_data, y, cv, metric, threshold, n_splits, random_state
    )
    with pd.ExcelWriter(output_dir / 'regression_structure.xlsx') as writer:
        coefficients.to_excel(writer, sheet_name='coeffs', index=False)
        model.to_excel(writer, sheet_name='model', index=False)
        cv['folds'].to_excel(writer, sheet_name='cv_folds', index=False)
        pd.DataFrame([prediction_metrics(y, final.fittedvalues)]).to_excel(writer, sheet_name='train_metrics', index=False)
        predictions = pd.DataFrame({
            'observed': y,
            'predicted': final.fittedvalues,
            'residual': final.resid,
        })
        predictions.to_excel(writer, sheet_name='predictions', index=False)
    save_figures(final, coefficients, output_dir / 'figures')
    manifest = {'input_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
                'python': platform.python_version(), 'metric': metric, 'n_splits': n_splits,
                'random_state': random_state, 'threshold': threshold, 'rows_prepared': len(X),
                'selected_features': selected, 'threshold_satisfied': significant,
                'cv_score': cv['score'], 'cv_rmse': cv['rmse'], 'unique_cv_evaluations': len(evaluator.cache),
                'limitations': ['Подготовка выполнена до разбиений CV',
                                'Отбор и отчётная оценка используют одинаковые разбиения',
                                'Фильтрация выбросов применяется к цене',
                                'Преобразователи не сохранены для прогноза новых строк']}
    (output_dir / 'run.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Отбор завершён: {len(selected)} признаков; CV {metric} = {cv['score']:.6f}")
    print('Созданные файлы:')
    for path in sorted(output_dir.rglob('*')):
        if path.is_file():
            print(path)
    return manifest


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Анализ данных и регрессия цены автомобилей')
    parser.add_argument('--data', type=Path, default=root / 'data' / 'Automobile_3.csv')
    parser.add_argument('--output', type=Path, default=root / 'outputs')
    parser.add_argument('--metric', choices=['r2', 'mape'], default='r2')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threshold', type=float, default=0.05)
    args = parser.parse_args()
    run_pipeline(args.data, args.output, args.metric, args.folds, args.seed, args.threshold)


if __name__ == '__main__':
    main()
