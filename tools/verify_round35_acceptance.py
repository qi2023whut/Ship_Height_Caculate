# tools/verify_round35_acceptance.py
"""
第三十五轮专项验收：README 精简重写

需求（用户原话）：
    「重写README文档，这是一个完整的项目，需要重新完善README，使得换个人来看也能快速上手，
      最好可以简洁明了；把核心功能说明清楚即可，例如实现了什么功能，如何运行项目等等；
      各部分操作如何，简单一点说明清楚即可，现在这个README内容太多太杂了」

本脚本核验三件事：
    A. README **结构** —— 是不是"简洁明了"（长度有上限、章节齐全、逐轮变更小节已移走）
    B. README **链接** —— 里面每一个相对链接、每一个锚点都必须能打开
    C. README **内容** —— 关键事实（怎么跑、怎么用、数据在哪、基线数字）在不在
    D. 五份文档是否同步（含历史章节号引用的失效声明）

运行：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round35_acceptance.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, 'README.md')

#: 重写后的 README 目标长度上限（行）—— 旧版 1861 行
MAX_LINES = 520
MIN_LINES = 150

#: 必须存在的二级章节
REQUIRED_SECTIONS = [
    '它能做什么', '快速开始', '界面使用说明', '典型工作流',
    '数据、模型与配置', '目录结构', '训练与打包', '测试与验收',
    '已知限制', '文档索引',
]

#: 必须出现的 8 个界面页签
REQUIRED_TABS = ['检测结果', '误差改正', '增强功能', '测量记录',
                 '数据库查询', '精度统计', '超限预警', '设置']

_results = []


def check(name, ok, detail=''):
    _results.append((name, bool(ok), detail))
    mark = 'OK  ' if ok else 'FAIL'
    print(f'  {mark} {name}' + (f'  [{detail}]' if detail else ''))
    return bool(ok)


def read(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def slugify(title):
    """GitHub 风格的标题锚点：小写、去标点、空格转连字符"""
    s = title.strip().lower()
    s = re.sub(r'[^\w\s一-鿿-]', '', s)
    s = re.sub(r'\s+', '-', s)
    return s


def baseline(text):
    """从 README §8 抽出回归基线：(套件数, 脚本断言数, 合计数)

    写法形如：``**38 个计数套件合计 2124 项断言 0 失败**（另 `pytest tests/` 34 项，合计 **2158 项**）``
    """
    m = re.search(r'(\d+) 个计数套件合计 (\d+) 项断言', text)
    m2 = re.search(r'合计 \*\*(\d+) 项\*\*', text)
    if not m or not m2:
        return None
    return int(m.group(1)), int(m.group(2)), int(m2.group(1))


def main():
    text = read(README)
    lines = text.splitlines()
    n = len(lines)

    print('=== 需求A：README 是不是"简洁明了" ===')
    check('需求A：README 行数在 150~520 之间（重写后不再超长）',
          MIN_LINES <= n <= MAX_LINES, f'{n} 行（旧版 1861 行）')
    check('需求A：README 有目录区块', '## 目录' in text)
    for sec in REQUIRED_SECTIONS:
        check(f'需求A：含章节「{sec}」', sec in text)
    check('需求A：一级标题含项目名', '智测千帆' in text.splitlines()[0])
    check('需求A：逐轮变更小节已从 README 移走', '轮调整（' not in text,
          '逐轮明细改由 docs/整理说明.md 承载')
    check('需求A：已删除的冗长章节（开源对标 / Roadmap）不再出现在 README',
          '对标优质开源项目' not in text and 'Roadmap' not in text)
    check('需求A：README 指向了逐轮明细文档',
          'docs/整理说明.md' in text and 'docs/验收测试报告.md' in text
          and 'docs/交接文档.md' in text)

    print('\n=== 需求B：README 里的链接都能打开 ===')
    md_links = re.findall(r'\[[^\]]*\]\(([^)]+)\)', text)
    bad_files = []
    for target in md_links:
        if target.startswith(('http://', 'https://', 'mailto:', '#')):
            continue
        path_part = target.split('#', 1)[0]
        if not path_part:
            continue
        if not os.path.exists(os.path.join(ROOT, path_part)):
            bad_files.append(target)
    check('需求B：所有相对链接指向的文件都存在',
          not bad_files, '共 %d 个链接' % len(md_links) +
          (f'，失效：{bad_files}' if bad_files else ''))

    headings = [ln.lstrip('#').strip() for ln in lines if ln.startswith('#')]
    slugs = {slugify(h) for h in headings}
    anchors = [t[1:] for t in md_links if t.startswith('#')]
    bad_anchors = [a for a in anchors if a not in slugs]
    check('需求B：目录里的锚点都能定位到标题',
          not bad_anchors, '共 %d 个锚点' % len(anchors) +
          (f'，失效：{bad_anchors}' if bad_anchors else ''))
    check('需求B：不再链接已删除的 scratch/ 目录', 'scratch/' not in text)

    print('\n=== 需求C：核心信息有没有说清楚 ===')
    facts = [
        ('怎么运行：直接跑脚本', 'python Core/main/main.py'),
        ('怎么运行：以模块方式跑', 'python -m Core.main.main'),
        ('怎么运行：进入项目目录', 'cd /d'),
        ('环境：conda 环境', 'conda activate ship'),
        ('环境：Python 版本要求', 'Python 3.10+'),
        ('依赖：主程序依赖清单', 'requirements/requirements.txt'),
        ('依赖：可选依赖清单', 'requirements/requirements-optional.txt'),
        ('依赖：缺依赖时自动降级', '自动降级'),
        ('模型：检测权重目录', 'models/'),
        ('模型：OCR 权重目录', 'assets/ocr_models/onnx'),
        # 程序数据统一落在项目内的 DataBase/，这里跟着 README §6 的真实默认路径走。
        ('数据：数据库默认路径', 'DataBase/data/ship_measurements.db'),
        ('数据：CSV 记录默认路径', 'measurements_YYYYMMDD.csv'),
        ('数据：导出目录', 'exports'),
        ('操作：图片模式需点按钮', '执行综合测量与高度计算'),
        ('操作：AIS 手动导入', 'AIS 数据文件'),
        ('操作：拖拽导入', '拖拽'),
        ('操作：界面缩放', '界面缩放'),
        ('操作：检测频率', '1 / 2 / 5 / 10 Hz'),
        ('测试：一键复跑命令', 'run_acceptance_battery.py'),
        ('测试：回归原始记录', 'logs/battery_round35.log'),
        ('训练：数据集体检脚本', 'training/check_dataset.py'),
        ('训练：训练脚本', 'training/train.py'),
        ('训练：评估脚本', 'training/validate.py'),
        ('打包：pyinstaller 命令', 'pyinstaller packaging/ShipHeight.spec'),
        ('打包：安装包命令', 'iscc packaging/ShipHeight.iss'),
        ('原理：测角交会公式', 'tan(θ_top)'),
        ('原理：精度瓶颈', '精度瓶颈'),
        ('限制：如实清单', '不是「配置没开」'),
    ]
    for label, needle in facts:
        check(f'需求C：{label}', needle in text, needle)

    for tab in REQUIRED_TABS:
        check(f'需求C：界面页签「{tab}」有说明', tab in text)

    check('需求C：已知限制覆盖畸变/标定/锚点三项',
          '畸变' in text and '标定' in text and '锚点' in text)
    check('需求C：已知限制里如实标注硬件接口为预留', '预留' in text)

    base = baseline(text)
    check('需求C：README §8 给出回归基线（套件数 / 断言数 / 合计数）',
          base is not None, str(base))
    suites_n, asserts_n, total_n = base if base else (0, 0, 0)
    check('需求C：README 里的基线是当前值（38 套件 / 2123 断言 / 2157 合计）',
          (suites_n, asserts_n, total_n) == (38, 2123, 2157),
          f'{suites_n} / {asserts_n} / {total_n}')

    print('\n=== 需求D：五份文档同步 ===')
    docs = {
        'docs/整理说明.md': ['第三十五轮', 'README'],
        'docs/验收测试报告.md': ['2.35', 'verify_round35_acceptance.py'],
        'docs/交接文档.md': ['1.1.28', 'verify_round35_acceptance.py'],
        'tools/README.md': ['verify_round35_acceptance.py', str(asserts_n)],
    }
    for rel, needles in docs.items():
        body = read(os.path.join(ROOT, rel))
        missing = [x for x in needles if x not in body]
        check(f'需求D：{rel} 已同步本轮', not missing,
              '缺：' + '、'.join(missing) if missing else '')

    # 历史章节号引用（README §3.x）在重写后失效 —— 三份 docs 都必须有失效声明
    stale_note = '历史引用'
    for rel in ['docs/整理说明.md', 'docs/验收测试报告.md', 'docs/交接文档.md']:
        body = read(os.path.join(ROOT, rel))
        check(f'需求D：{rel} 声明了「README 旧章节号引用已失效」',
              stale_note in body and ('§3.' in body))

    # 五份文档里的回归基线数字必须一致（以 README §8 为准）
    for rel in ['README.md', 'tools/README.md', 'docs/验收测试报告.md', 'docs/交接文档.md']:
        body = read(os.path.join(ROOT, rel))
        check(f'需求D：{rel} 里的回归基线与 README 一致（{asserts_n} / {total_n} / {suites_n}）',
              str(asserts_n) in body and str(total_n) in body
              and f'{suites_n} 个计数套件' in body)

    passed = sum(1 for _, ok, _ in _results if ok)
    failed = len(_results) - passed
    print('\n' + '=' * 60)
    print(f'通过 {passed} 项，失败 {failed} 项')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
