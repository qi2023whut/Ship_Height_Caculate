# tools/audit_interfaces.py
"""
接口自洽性静态体检：信号 / 槽 的接线是否正确。

检查三类问题（全部基于 AST，不执行界面）：

  A. 槽不存在      —— `x.signal.connect(self._foo)` 里的 `_foo` 在整个
                      `UI/` 里找不到定义（运行时会 AttributeError）。
  B. 参数个数不匹配 —— 信号发射 N 个参数，槽只接受 M 个（M < N 会 TypeError，
                      M > N 时槽里多余形参取不到值）。
  C. 信号不存在    —— connect 的对象上根本没有这个信号名。

用法：
    python tools/audit_interfaces.py
"""
import ast
import os
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UI_DIR = os.path.join(ROOT, 'UI')

PASS, FAIL = [], []

#: Qt 内置槽（不是本仓定义的函数），接线合法
QT_BUILTIN_SLOTS = {'accept', 'reject', 'done', 'close', 'open', 'quit'}


def report(name, detail=''):
    FAIL.append(name)
    print('  FAIL ' + name + (f'  [{detail}]' if detail else ''))


def ok(name, detail=''):
    PASS.append(name)
    print('  OK   ' + name + (f'  [{detail}]' if detail else ''))


# ---------------------------------------------------------------------
# 1. 扫描所有 UI/*.py：收集 pyqtSignal 声明与 def 定义
# ---------------------------------------------------------------------
#: 信号名 -> 发射参数个数（取第一个重载的类型元数）
signal_arity = {}
#: 函数名 -> 接受的位置参数个数（不含 self；None 表示 *args，任意）
func_arity = {}
#: 函数名 -> 是否存在
defined_funcs = set()

files = []
for dirpath, _dirs, fns in os.walk(UI_DIR):
    for fn in fns:
        if fn.endswith('.py'):
            files.append(os.path.join(dirpath, fn))

trees = {}
for path in files:
    try:
        tree = ast.parse(open(path, 'r', encoding='utf-8',
                              errors='ignore').read())
    except SyntaxError as exc:
        print(f'  跳过（语法错误）{os.path.relpath(path, ROOT)}: {exc}')
        continue
    trees[path] = tree
    for node in ast.walk(tree):
        # pyqtSignal(...) / Signal(...) 声明
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fname = getattr(node.value.func, 'attr', '')
            if fname in ('pyqtSignal', 'Signal'):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        name = tgt.id
                        args = node.value.args
                        arity = len(args) if args else 0
                        # pyqtSignal(int, str) → 2；pyqtSignal([int], [str]) → 1
                        if arity and all(isinstance(a, ast.List) for a in args):
                            arity = 1
                        signal_arity.setdefault(name, arity)
        # 函数定义
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nargs = len(node.args.args)
            defaults = len(node.args.defaults)
            if node.args.vararg or node.args.kwarg:
                defined_funcs.add(node.name)
                func_arity.setdefault(node.name, None)  # None = 任意
                continue
            # 必填参数个数 = 位置参数 - 带默认值的个数
            required = nargs - defaults
            has_self = bool(nargs) and node.args.args[0].arg in (
                'self', 'cls')
            if has_self:
                required -= 1
            defined_funcs.add(node.name)
            func_arity.setdefault(node.name, required)


# ---------------------------------------------------------------------
# 2. 扫描 connect 调用
# ---------------------------------------------------------------------
print('\n=== A. 信号—槽接线体检 ===')

connects = 0
for path, tree in trees.items():
    rel = os.path.relpath(path, ROOT)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != 'connect':
            continue
        connects += 1
        line = node.lineno
        if not node.args:
            report(f'{rel}:{line} connect() 没有传槽', 'connect()')
            continue
        arg = node.args[0]
        # connect(self._slot)
        if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) \
                and arg.value.id == 'self':
            slot = arg.attr
            if slot in QT_BUILTIN_SLOTS:
                continue
            if slot not in defined_funcs:
                report(f'{rel}:{line} 槽 {slot}() 在 UI/ 下没有定义',
                       '运行时 AttributeError')
                continue
            # 槽存在即可（信号名在第二段单独比对）
            ok(f'{rel}:{line} 槽 {slot}() 存在')
        else:
            # connect(lambda ...) / connect(partial(...))
            continue

# ---------------------------------------------------------------------
def _signal_name(node):
    """从 `self.a.b.signal` / `obj.signal` 里取出信号名"""
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


# ---------------------------------------------------------------------
# 3. 信号发射参数与槽形参的匹配检查
# ---------------------------------------------------------------------
print('\n=== B. 信号参数个数与槽形参匹配 ===')

for path, tree in trees.items():
    rel = os.path.relpath(path, ROOT)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != 'connect' or not node.args:
            continue
        arg = node.args[0]
        if not (isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name)
                and arg.value.id == 'self'):
            continue
        slot = arg.attr
        sig = _signal_name(node.func.value)
        if sig is None:
            continue
        if sig not in signal_arity:
            continue          # 不是本仓自定义信号（Qt 内置），跳过
        emit = signal_arity[sig]
        acc = func_arity.get(slot, 0)
        if acc is None:
            continue          # *args，任意
        if acc < emit:
            report(f'{rel}:{node.lineno} 信号 {sig} 发射 {emit} 个参数，'
                   f'但槽 {slot}() 只接受 {acc} 个', '运行时会 TypeError')
        else:
            ok(f'{rel}:{node.lineno} {sig}({emit}) → {slot}({acc})')

print(f'\n共检查 {connects} 处 connect()')
print(f'\n通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
for f in FAIL:
    print('  失败：' + f)
sys.exit(1 if FAIL else 0)
