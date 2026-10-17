import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = (
    'Описательная_статистика.ipynb',
    'Предварительная_обработка_данных.ipynb',
    'Оптимальная_регрессия.ipynb',
    'Анализ_структуры_модели_регрессии.ipynb',
)


def main():
    parser = argparse.ArgumentParser(description='Последовательный запуск автомобильной регрессии')
    parser.add_argument('--timeout', type=int, default=600)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not (root / 'data' / 'Automobile_3.csv').is_file():
        parser.error('Нужен файл data/Automobile_3.csv')
    output = root / 'outputs'
    output.mkdir(exist_ok=True)
    for name in NOTEBOOKS:
        print(name, flush=True)
        notebook = nbformat.read(root / name, as_version=4)
        client = NotebookClient(notebook, timeout=args.timeout, kernel_name='python3',
                                resources={'metadata': {'path': str(root)}})
        try:
            client.execute()
        finally:
            nbformat.write(notebook, output / name)
    print('Созданные файлы:')
    for path in [root / 'X_prepared.csv', root / 'y_prepared.csv', root / 'regression_structure.xlsx']:
        if path.exists():
            print(path)
    for path in sorted(output.glob('*.ipynb')):
        print(path)


if __name__ == '__main__':
    main()
