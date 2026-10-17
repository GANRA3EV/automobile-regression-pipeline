import ast
from collections import defaultdict
import io
import json
from pathlib import Path
import tokenize


def verify():
    root = Path(__file__).resolve().parents[1]
    bodies = defaultdict(list)
    paths = [root / 'run_all.py', *sorted((root / 'pipeline').glob('*.py')),
             *sorted((root / 'tests').glob('*.py')), Path(__file__).resolve()]
    for path in paths:
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source)
        if any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(source).readline)):
            raise ValueError(f'Найден комментарий: {path.name}')
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = ast.Module(body=node.body, type_ignores=[])
                if len(ast.unparse(body).splitlines()) >= 5:
                    bodies[ast.dump(body, include_attributes=False)].append(f'{path.name}:{node.lineno}')
    duplicates = [locations for locations in bodies.values() if len(locations) > 1]
    if duplicates:
        raise ValueError(f'Повторяющиеся тела функций: {duplicates}')
    notebook = json.loads((root / 'Анализ_автомобилей.ipynb').read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
            if cell.get('outputs') or cell.get('execution_count') is not None:
                raise ValueError('В блокноте сохранены результаты')
    print(f'Проверены {len(paths)} файлов Python; одинаковые тела функций не найдены')


if __name__ == '__main__':
    verify()
