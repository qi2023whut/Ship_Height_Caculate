# tools/audit_calls.py
"""
调用点参数体检（静态）

用 AST 扫全仓的函数定义与调用点，检查"接口有没有把参数正确传进去"：

1. **必填参数没传够**：被调函数有必填形参，调用点却少给了
   （位置参数不够、关键字也没补齐）。
2. **多传了参数**：调用点传了被调函数根本不接受的参数（拼错名字最常见）。

判定范围**只限本仓定义的函数**，并且通过 import 关系解析限定名：
`from Core.x import y` → `Core.x.y`；`import Core.x` → `Core.x.y`；
类内 `self.foo()` → `当前类.foo`。
第三方库（PyQt / numpy / json…）不在索引里，因此不会被误判。

用法：
    python tools/audit_calls.py
退出码 0 = 无缺陷。
"""
import ast
import os
import sys
from typing import Dict, List, Optional, Set, Tuple

sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAN_DIRS = ('Core', 'UI', 'tools')

#: 这些目录下的文件视为"本仓模块"
LOCAL_ROOTS = ('Core', 'UI', 'tools')


class FuncInfo:
    """一个函数定义的关键信息"""

    def __init__(self, node: ast.FunctionDef, qualname: str,
                 is_method: bool = False):
        self.node = node
        self.qualname = qualname
        self.is_method = is_method
        a = node.args
        self.pos_args = list(a.posonlyargs) + list(a.args)
        self.kwonly = list(a.kwonlyargs)
        self.defaults = a.defaults
        self.kw_defaults = a.kw_defaults
        self.vararg = a.vararg
        self.kwarg = a.kwarg
        self.is_static = any(
            isinstance(d, ast.Name) and d.id == 'staticmethod'
            for d in node.decorator_list)
        self.is_class = any(
            isinstance(d, ast.Name) and d.id == 'classmethod'
            for d in node.decorator_list)
        self.is_property = any(
            isinstance(d, ast.Name) and d.id == 'property'
            for d in node.decorator_list)

    @property
    def accepted(self) -> Set[str]:
        names = {a.arg for a in self.pos_args} | {a.arg for a in self.kwonly}
        return names

    @property
    def required_pos(self) -> List[str]:
        """必填的位置参数名（去掉 self/cls 与有默认值的）"""
        # 默认值绑定在**最后** n_def 个位置参数上
        n_def = len(self.defaults)
        first_default = len(self.pos_args) - n_def
        out = []
        for i, a in enumerate(self.pos_args):
            if i >= first_default:
                continue          # 有默认值
            if i == 0 and a.arg in ('self', 'cls') and not self.is_static:
                continue          # 实例/类方法的绑定参数由调用方隐式提供
            out.append(a.arg)
        return out

    @property
    def required_kwonly(self) -> List[str]:
        out = []
        for a, d in zip(self.kwonly, self.kw_defaults):
            if d is None:
                out.append(a.arg)
        return out


def module_name(path: str) -> str:
    rel = os.path.relpath(path, ROOT).replace('\\', '/')
    if rel.endswith('.py'):
        rel = rel[:-3]
    if rel.endswith('/__init__'):
        rel = rel[:-len('/__init__')]
    return rel.replace('/', '.')


# ----------------------------------------------------------------------
def collect_defs(tree: ast.AST, mod: str) -> Dict[str, FuncInfo]:
    """收集本模块的函数定义：模块级函数 + 类方法"""
    out: Dict[str, FuncInfo] = {}

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = FuncInfo(node, f'{mod}.{node.name}')
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    key = f'{node.name}.{item.name}'
                    out[key] = FuncInfo(item, f'{mod}.{key}', is_method=True)
    return out


def collect_imports(tree: ast.AST) -> Dict[str, str]:
    """
    收集"名字 → 本仓限定名"的映射

    :return: {'y': 'Core.x.y', 'Core.x': 'Core.x', ...}
    """
    out: Dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:          # 相对导入，跳过
                continue
            base = node.module or ''
            if not base.split('.')[0] in LOCAL_ROOTS:
                continue
            for alias in node.names:
                out[alias.asname or alias.name] = f'{base}.{alias.name}'
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] in LOCAL_ROOTS:
                    out[alias.name] = alias.name
    return out


def class_of(node: ast.AST) -> Optional[str]:
    """返回该 AST 节点所属的类名（在类体里则返回类名，否则 None）"""
    return getattr(node, '_owner_class', None)


# ----------------------------------------------------------------------
def main() -> int:
    files: List[str] = []
    for d in SCAN_DIRS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, d)):
            dirnames[:] = [x for x in dirnames
                           if x not in ('__pycache__', '.git',
                                        'ultralytics-8.3.163')]
            for fn in filenames:
                if fn.endswith('.py'):
                    files.append(os.path.join(dirpath, fn))

    trees: Dict[str, ast.AST] = {}
    mods: Dict[str, str] = {}
    for path in files:
        try:
            with open(path, 'r', encoding='utf-8') as fh:
                src = fh.read()
            tree = ast.parse(src, filename=path)
        except Exception as exc:
            print(f'[跳过] {path}: {exc}')
            continue
        rel = os.path.relpath(path, ROOT)
        trees[rel] = tree
        mods[rel] = module_name(path)

    # 全仓函数索引：限定名 → FuncInfo
    registry: Dict[str, FuncInfo] = {}
    for rel, tree in trees.items():
        for key, info in collect_defs(tree, mods[rel]).items():
            registry[info.qualname] = info

    problems: List[str] = []
    checked = 0

    for rel, tree in trees.items():
        mod = mods[rel]
        imports = collect_imports(tree)
        local = collect_defs(tree, mod)

        # 标记每个节点所属的类（用于 self.method() 解析）
        for node in ast.walk(tree):
            owner = getattr(node, '_owner_class', None)
            for child in ast.iter_child_nodes(node):
                if not hasattr(child, '_owner_class'):
                    child._owner_class = owner
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                node._owner_class = None
                for child in ast.walk(node):
                    if not hasattr(child, '_owner_class'):
                        child._owner_class = node.name

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue

            target: Optional[FuncInfo] = None
            label = ''

            func = node.func
            if isinstance(func, ast.Name):
                name = func.id
                if name in local:
                    target = local[name]
                elif name in imports:
                    qual = imports[name]
                    if qual in registry:
                        target = registry[qual]
                        label = qual
                if target is not None and not label:
                    label = target.qualname
            elif isinstance(func, ast.Attribute):
                base = func.value
                attr = func.attr
                if isinstance(base, ast.Name):
                    owner = getattr(node, '_owner_class', None)
                    if base.id == 'self' and owner:
                        key = f'{owner}.{attr}'
                        if key in local:
                            target = local[key]
                            label = target.qualname
                    elif base.id in imports:
                        qual = f'{imports[base.id]}.{attr}'
                        if qual in registry:
                            target = registry[qual]
                            label = qual

            if target is None or target.is_property:
                continue

            # 关键字里带 ** 展开的，静态不可判
            if any(kw.arg is None for kw in node.keywords):
                continue

            checked += 1
            kw_names = {kw.arg for kw in node.keywords if kw.arg}

            # ① 传入不存在的关键字参数
            if target.kwarg is None:
                for kw in node.keywords:
                    if kw.arg and kw.arg not in target.accepted:
                        problems.append(
                            f'{rel}:{node.lineno}  {label}() 传入不存在的参数 '
                            f'"{kw.arg}"')

            # ② 必填参数没传够
            n_pos = len(node.args)
            filled_pos = set()
            # 实例方法 / 类方法的第一个形参（self / cls）由调用方隐式提供，
            # 所以调用点的第 1 个位置参数对应的是 pos_args[1]。
            offset = 1 if (target.is_method and not target.is_static) else 0
            slot = target.pos_args[offset:]
            if n_pos <= len(slot):
                filled_pos = {a.arg for a in slot[:n_pos]}
            missing = [a for a in target.required_pos
                       if a not in filled_pos and a not in kw_names]
            missing += [a for a in target.required_kwonly
                        if a not in kw_names]
            if missing:
                problems.append(
                    f'{rel}:{node.lineno}  {label}() 缺少必填参数: '
                    f'{", ".join(missing)}')

    print('=' * 68)
    print('调用点参数体检')
    print('=' * 68)
    print(f'扫描文件 {len(files)} 个，判定调用点 {checked} 处')
    print(f'问题 {len(problems)} 处')
    if problems:
        for p in problems:
            print(f'  [问题] {p}')
        return 1
    print('  [通过] 未发现必填参数缺失 / 传入多余参数的调用')
    return 0


if __name__ == '__main__':
    sys.exit(main())
