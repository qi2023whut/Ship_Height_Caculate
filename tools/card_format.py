# tools/card_format.py
"""
检测结果卡片 HTML 的解析小工具（第二十四轮起共用）。

第二十四轮起卡片不再用 Qt 富文本表格（`<table>` / `<td>` / `colspan` 会把
中文压成竖排），改成 **div 行** 结构：

    <div style='padding: 5px 0; ...'>   ← 一行
        <span style='white-space: nowrap;'>标签：数值</span>
        &nbsp;&nbsp;&nbsp;
        <span style='white-space: nowrap;'>标签：数值</span>
    </div>

三个验收脚本都要按"行 → 项 → 标签"核对卡片内容，这里放一份共用实现，
避免每个脚本各写一份、格式一改就三处一起飘。
"""
import re

__all__ = ['card_rows', 'row_items', 'row_labels', 'card_items']

# 行内分隔符（普通空格在 HTML 里会被折叠，必须用 &nbsp;）
GAP = '&nbsp;&nbsp;&nbsp;'


def card_rows(html):
    """把卡片 HTML 拆成若干行（每行 = 若干「标签：数值」项）

    行与行之间用 `<div style='padding: 5px 0;` 开头，先跳过 style 属性
    剩余部分（到第一个 '>' 为止），再截到第一个 `</div>`（行内只有 span，
    没有嵌套 div）。
    """
    parts = html.split("<div style='padding: 5px 0;")
    rows = []
    for p in parts[1:]:
        body = p.split('>', 1)[1] if '>' in p else p
        rows.append(body.split("</div>")[0])
    return rows


def row_items(row_html):
    """一行里的所有项（去标签后的纯文本），例如 ['船舶 1', '置信度：85%']"""
    out = []
    for chunk in row_html.split(GAP):
        chunk = chunk.strip()
        if not chunk:
            continue
        out.append(re.sub(r"<[^>]+>", "", chunk).strip())
    return out


def row_labels(items):
    """取一项的标签部分（'置信度：85%' -> '置信度'）"""
    return [i.split('：')[0] for i in items]


def card_items(html):
    """整张卡片的行 → 项结构"""
    return [row_items(r) for r in card_rows(html)]
