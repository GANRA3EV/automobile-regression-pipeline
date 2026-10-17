import ast
import io
import json
from pathlib import Path
import tokenize


def main():
    root = Path(__file__).resolve().parents[1]
    notebooks = sorted(root.glob('*.ipynb'))
    if len(notebooks) != 4:
        raise ValueError('Ожидались четыре ноутбука')
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding='utf-8'))
        for index, cell in enumerate(notebook['cells'], 1):
            if cell['cell_type'] != 'code':
                continue
            code = ''.join(cell['source'])
            ast.parse(code)
            tokens = tokenize.generate_tokens(io.StringIO(code).readline)
            if any(token.type == tokenize.COMMENT for token in tokens):
                raise ValueError(f'{path.name}, ячейка {index}: найден комментарий')
            if cell.get('outputs') or cell.get('execution_count') is not None:
                raise ValueError(f'{path.name}, ячейка {index}: сохранены результаты запуска')
            if '/Users/' in code or 'C:\\Users\\' in code:
                raise ValueError(f'{path.name}, ячейка {index}: найден личный путь')
        print(path.name, 'OK')


if __name__ == '__main__':
    main()
