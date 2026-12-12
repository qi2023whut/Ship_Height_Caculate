# tools/verify_round34_acceptance.py
"""
第三十四轮验收脚本：代码清理（注释精简 / 无用代码删除 / 冗余导入清除）。

本轮需求（用户原话）：

  "优化代码，然后代码中的注释只保留核心重点的注释即可；不用太详细；
   另外如果有用不到内容，或代码可在项目中删去"

拆成三条可核验的主线：

  需求A  **注释只保留核心重点**
         A-1 Core/UI 源文件的注释行占比 ≤ 20%
         A-2 Core/UI 源文件的最长**连续注释块** ≤ 12 行
         A-3 重点文件更严：optical_flow ≤ 8、signal_filters ≤ 8、
             screen_ops ≤ 6、height_corrector ≤ 8 行
         A-4 模块 docstring：Core/UI ≤ 20 行，tools/tests ≤ 50 行
         A-5 关键信息**仍在**（光流判据的 k 值、融合夹紧方向、
             卡尔曼预热样本数、e1 的符号推导、Hampel 看原始信号…）

  需求B  **删掉项目里用不到的内容**
         B-1 全仓不存在"从未被调用"的私有方法
         B-2 全仓不存在未使用的导入（``# noqa: F401`` 标注的对外转出除外）
         B-3 被删/被改的代码没有影响功能（核心模块可导入、行为不变）

  需求C  **删除可再生产物**
         ``scratch/``（诊断脚本 + 截图 + JSON）与 ``DataBase/exports/``
         属可随时再生成的临时产物，要求已移出版本库并写入 .gitignore。

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round34_acceptance.py
"""
import ast
import io
import os
import subprocess
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS, FAIL = [], []

#: 参与扫描的源码目录
SRC_DIRS = ('Core', 'UI', 'tools', 'tests')

#: 产品代码目录（注释/docstring 的严格阈值作用于此）
PRODUCT_DIRS = ('Core', 'UI')

#: 开发工具目录（docstring 阈值放宽：验收脚本要记录各轮需求清单）
TOOL_DIRS = ('tools', 'tests')

#: 视为"项目自有代码"的排除路径（第三方源码目录不参与死代码判定）
SKIP_PATHS = ('ultralytics',)

#: 注释占比上限（%），只对 ≥150 行的文件判定
MAX_COMMENT_RATIO = 20.0
MIN_LINES_FOR_RATIO = 150

#: Core/UI 的最长连续注释块上限（行）
MAX_COMMENT_BLOCK = 12

#: 重点文件的最长连续注释块上限（行）
STRICT_BLOCK_LIMITS = (
    ('Core/waterline/optical_flow.py', 8),
    ('Core/tracking/signal_filters.py', 8),
    ('UI/mixins/screen_ops.py', 6),
    ('Core/correction/height_corrector.py', 8),
)

#: 模块 docstring 上限（行）
MAX_DOCSTRING_PRODUCT = 20
MAX_DOCSTRING_TOOLS = 50

#: 允许"没有被调用"的私有方法（附理由）
DEAD_METHOD_EXEMPT = {
    '_selected_keys': 'UI/panels_alert.py：第十四轮验收脚本以 hasattr 断言其存在',
}


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print('\n=== ' + title + ' ===')


def _read(rel):
    with io.open(os.path.join(ROOT, rel), encoding='utf-8') as fh:
        return fh.read()


def _source_files():
    """项目自有的 .py 文件（排除第三方源码与 __pycache__）"""
    out = []
    for top in SRC_DIRS:
        for base, dirs, files in os.walk(os.path.join(ROOT, top)):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for fn in files:
                if not fn.endswith('.py'):
                    continue
                rel = os.path.relpath(os.path.join(base, fn), ROOT)
                rel = rel.replace(os.sep, '/')
                if any(p in rel for p in SKIP_PATHS):
                    continue
                out.append(rel)
    return sorted(out)


def _is_product(rel):
    return rel.startswith('Core/') or rel.startswith('UI/')


def _comment_blocks(lines):
    """最长**连续**注释块（空行会断开），返回 (长度, 起始行号)"""
    best, best_at, i, n = 0, 0, 0, len(lines)
    while i < n:
        if lines[i].strip().startswith('#'):
            j = i
            while j < n and lines[j].strip().startswith('#'):
                j += 1
            if (j - i) > best:
                best, best_at = j - i, i + 1
            i = j
        else:
            i += 1
    return best, best_at


# ===========================================================================
# 需求A：注释只保留核心重点
# ===========================================================================
def _req_a_code():
    section('需求A-1：注释行占比 ≤ 20%')

    heavy = []
    for rel in _source_files():
        if not _is_product(rel):
            continue
        lines = _read(rel).split('\n')
        if len(lines) < MIN_LINES_FOR_RATIO:
            continue
        c = sum(1 for l in lines if l.strip().startswith('#'))
        ratio = c / len(lines)
        if ratio > MAX_COMMENT_RATIO / 100.0:
            heavy.append(f'{rel}({ratio:.0%})')
    check('需求A：Core/UI 没有源文件的注释行占比超过 20%',
          not heavy, '、'.join(heavy) if heavy else '无')

    section('需求A-2：最长连续注释块 ≤ 12 行')

    bad = []
    for rel in _source_files():
        if not _is_product(rel):
            continue
        lines = _read(rel).split('\n')
        worst, at = _comment_blocks(lines)
        if worst > MAX_COMMENT_BLOCK:
            bad.append(f'{rel}:{at}({worst}行)')
    check('需求A：Core/UI 没有源文件的最长连续注释块超过 12 行',
          not bad, '、'.join(bad) if bad else '无')

    section('需求A-3：重点文件的注释块更严格')

    for rel, limit in STRICT_BLOCK_LIMITS:
        lines = _read(rel).split('\n')
        worst, at = _comment_blocks(lines)
        check(f'需求A：{rel} 最长连续注释块 ≤ {limit} 行',
              worst <= limit, f'实测 {worst} 行（起始行 {at}）')

    section('需求A-4：模块 docstring 长度')

    long_doc = []
    for rel in _source_files():
        doc = ast.get_docstring(ast.parse(_read(rel)))
        if not doc:
            continue
        limit = MAX_DOCSTRING_PRODUCT if _is_product(rel) else MAX_DOCSTRING_TOOLS
        if len(doc.split('\n')) > limit:
            long_doc.append(f'{rel}({len(doc.split(chr(10)))}行)')
    check('需求A：没有源文件的模块 docstring 超过阈值'
          f'（Core/UI ≤ {MAX_DOCSTRING_PRODUCT} 行，tools/tests ≤ {MAX_DOCSTRING_TOOLS} 行）',
          not long_doc, '、'.join(long_doc) if long_doc else '无')


def _req_a_content():
    section('需求A-5：核心信息仍在注释里（清理没有把关键参数/约束删掉）')

    of = _read('Core/waterline/optical_flow.py')
    for needle in ('flow_coh_k', 'flow_coh_pct', 'flow_ref_margin_px',
                   'flow_coh_sustain', 'flow_coh_floor',
                   'fuse_max_downward_px', 'fuse_density_trust_conf',
                   'kalman_warmup_samples'):
        check(f'需求A：optical_flow.py 仍保留关键参数 {needle}',
              needle in of, '')
    check('需求A：注释里仍说明"水线更低 = 高度更高"的夹紧方向',
          '更低' in of and 'fuse_max_downward_px' in of, '')
    check('需求A：注释里仍说明预热（第一帧不稳）的原因',
          'kalman_warmup_samples' in of and '预热' in of, '')

    sk = _read('Core/tracking/signal_filters.py')
    check('需求A：signal_filters.py 仍保留"Hampel 必须看原始信号"的要点',
          'Hampel' in sk and '原始' in sk, '')
    check('需求A：signal_filters.py 仍保留滤波器与病情的对应表',
          'Hampel 滤波器' in sk and '判据迟滞' in sk, '')

    so = _read('UI/mixins/screen_ops.py')
    check('需求A：screen_ops.py 仍说明"不做几何缩放"的主流做法',
          '不做几何缩放' in so and '铺满' in so, '')

    hc = _read('Core/correction/height_corrector.py')
    check('需求A：height_corrector.py 仍保留 e1 的符号推导要点',
          'e1_px = h_refined - h_bbox' in hc, '')

    ap = _read('Core/utils/app_paths.py')
    check('需求A：app_paths.py 仍说明"用户数据根目录不覆盖"的约束',
          '用户数据根目录' in ap, '')


# ===========================================================================
# 需求B：删掉用不到的内容
# ===========================================================================
def _req_b_dead_methods():
    section('需求B-1：全仓不存在"从未被调用"的私有方法')

    files = _source_files()
    sources = {rel: _read(rel) for rel in files}
    trees = {rel: ast.parse(src) for rel, src in sources.items()}

    # 全仓名字出现次数（含属性访问）
    usage = {}
    for rel, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                usage[node.id] = usage.get(node.id, 0) + 1
            elif isinstance(node, ast.Attribute):
                usage[node.attr] = usage.get(node.attr, 0) + 1
            elif isinstance(node, ast.alias):
                key = node.asname or node.name.split('.')[-1]
                usage[key] = usage.get(key, 0) + 1

    dead = []
    for rel, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
                if not name.startswith('_') or name.startswith('__'):
                    continue
                if usage.get(name, 0) == 0 and name not in DEAD_METHOD_EXEMPT:
                    dead.append(f'{rel}:{node.lineno} {name}')
    check('需求B：没有未被调用的私有方法', not dead,
          '、'.join(dead) if dead else '无')

    # 本轮实际删掉的那几个，确认确实已不存在
    for rel, name in (('Core/measurement/edge_gate.py', 'as_dict'),
                      ('Core/tracking/scalar_kalman.py', 'predict_value'),
                      ('Core/tracking/scalar_kalman.py', 'covariance'),
                      ('Core/waterline/optical_flow.py', 'reset_fusion_state'),
                      ('UI/dialogs.py', 'reset_pip_position'),
                      ('Core/correction/attitude.py', '_text_free_mask')):
        check(f'需求B：{rel}::{name} 已删除',
              f'def {name}' not in sources[rel], '')


def _req_b_unused_imports():
    section('需求B-2：没有未使用的导入')

    unused = []
    for rel in _source_files():
        if rel == 'UI/mixins/common.py':
            continue  # 星号再导出的聚合模块
        src = _read(rel)
        lines = src.split('\n')
        tree = ast.parse(src)
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                used.add(node.value.id)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == '__future__':
                continue
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            # 整个 import 语句上标注了 noqa（对外转出 / 冒烟测试）→ 跳过
            stmt = '\n'.join(lines[node.lineno - 1:node.end_lineno])
            if 'noqa' in stmt:
                continue
            for a in node.names:
                if a.name == '*':
                    continue
                nm = (a.asname or a.name).split('.')[0]
                if nm not in used and src.count(nm) <= 1:
                    unused.append(f'{rel}:{node.lineno} {nm}')
    check('需求B：没有未使用的导入', not unused,
          '、'.join(unused[:8]) if unused else '无')


def _req_b_behaviour():
    section('需求B-3：被删/被改的代码没有影响功能')

    try:
        from Core.measurement.edge_gate import EdgeStabilityGate
        from Core.tracking.scalar_kalman import ScalarKalmanFilter
        from Core.tracking.signal_filters import HampelFilter
        from Core.waterline.optical_flow import ShipWaterlineDetector
        from Core.utils.app_paths import find_model_file
        check('需求B：核心模块可正常导入', True, '')
        check('需求B：导入到的符号确实可用',
              callable(ShipWaterlineDetector) and callable(find_model_file), '')
    except Exception as exc:
        check('需求B：核心模块可正常导入', False, repr(exc))
        return

    # EdgeStabilityGate：删了 as_dict 之后，判定逻辑照旧
    gate = EdgeStabilityGate()
    for v in (100.0, 101.0, 99.0, 100.5):
        gate.filter_value(7, v, box_height=50.0)
    held = gate.filter_value(7, 400.0, box_height=50.0)
    check('需求B：EdgeStabilityGate 仍能判离群并保持上次值',
          held.held and abs(held.value - 100.5) < 1e-6,
          f'held={held.held} value={held.value}')
    stats = gate.stats
    check('需求B：EdgeStabilityGate 的诊断计数仍工作',
          stats['held'] >= 1 and stats['rejected'] >= 1, str(stats))

    # ScalarKalmanFilter：删了 covariance / predict_value 之后仍可用
    kf = ScalarKalmanFilter()
    for v in (100.0, 102.0, 101.0):
        kf.update(v)
    check('需求B：ScalarKalmanFilter 的 position / velocity 仍可用',
          abs(kf.position - 101.0) < 2.0 and kf.initialized,
          f'pos={kf.position:.2f} v={kf.velocity:.3f}')
    check('需求B：ScalarKalmanFilter 的 stats 仍可用',
          isinstance(kf.stats, dict) and 'updates' in kf.stats, str(kf.stats))

    # HampelFilter：update() 返回 (值, 是否剔除)，尖刺要被顶替
    h = HampelFilter(window=5, n_sigma=3.0)
    series = [10.0, 10.2, 9.9, 10.1, 100.0, 10.0, 10.1, 10.0, 10.2, 10.0]
    out = [h.update(v) for v in series]
    values = [o[0] if isinstance(o, tuple) else o for o in out]
    check('需求B：HampelFilter 仍剔除单帧尖刺',
          max(abs(values[4] - 10.0), abs(values[4] - 10.1)) < 5.0,
          f'out[4]={values[4]:.2f}')

    # panels_alert：_selected_keys 已改为真实调用（消除重复实现）
    try:
        from UI.panels_alert import AlertPanel
        check('需求B：AlertPanel 仍保留 _selected_keys（第十四轮断言依赖）',
              hasattr(AlertPanel, '_selected_keys'), '')
    except Exception as exc:
        check('需求B：AlertPanel 可正常导入', False, repr(exc))


# ===========================================================================
# 需求C：删除可再生产物
# ===========================================================================
def _req_c():
    section('需求C：临时/可再生产物已移出版本库')

    gi = _read('.gitignore')
    check('需求C：.gitignore 已忽略 scratch/',
          'scratch/' in gi, '')
    check('需求C：.gitignore 已忽略 DataBase/exports/',
          'DataBase/exports/' in gi, '')

    tracked = subprocess.run(
        ['git', 'ls-files'], cwd=ROOT, capture_output=True, text=True,
        encoding='utf-8', errors='replace').stdout.split('\n')
    tracked = [t for t in tracked if t.strip()]
    check('需求C：版本库里不再有 scratch/ 的文件',
          not any(t.startswith('scratch/') for t in tracked),
          f'共 {len(tracked)} 个受版本管理的文件')
    check('需求C：版本库里不再有 DataBase/exports/ 的文件',
          not any(t.startswith('DataBase/exports/') for t in tracked), '')

    check('需求C：工作区里 scratch/ 目录已不存在',
          not os.path.isdir(os.path.join(ROOT, 'scratch')), '')


# ===========================================================================
def main():
    print('=' * 70)
    print('第三十四轮验收：代码清理（注释精简 / 无用代码删除 / 冗余导入清除）')
    print('=' * 70)

    _req_a_code()
    _req_a_content()
    _req_b_dead_methods()
    _req_b_unused_imports()
    _req_b_behaviour()
    _req_c()

    print('\n' + '=' * 70)
    print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
    if FAIL:
        for f in FAIL:
            print('  FAIL ' + f)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
