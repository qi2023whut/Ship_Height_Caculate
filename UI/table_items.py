# UI/table_items.py
"""
表格单元的通用实现

单独成模块的原因：``UI.mixins`` 包里既有依赖 ``UI.panels_stats`` 的
``ui_builders``，而 ``UI.panels_stats`` 又需要"可按数值排序"的单元项。
如果把 :class:`SortableTableItem` 放在 ``UI.mixins.common`` 里，
导入链就会变成

    panels_stats → mixins.common → mixins.__init__ → ui_builders → panels_stats

形成**循环导入**。放在这个中立模块里就没有这个问题。
"""
from PyQt5.QtWidgets import QTableWidgetItem


class SortableTableItem(QTableWidgetItem):
    """
    可排序的表格单元

    Qt 默认按**显示文本**排序，于是 "9.5" 会排在 "10.2" 前面 —— 高度、距离
    这些数值列排出来是乱的。这里把真正用于比较的键（数字或时间）单独存一份，
    排序按键走，显示仍是格式化后的文本。
    """

    def __init__(self, text: str, sort_key=None):
        super().__init__(str(text))
        self._sort_key = sort_key

    def __lt__(self, other) -> bool:
        if not isinstance(other, SortableTableItem):
            return super().__lt__(other)
        a, b = self._sort_key, other._sort_key
        # 键缺失（None）的一律排最后
        if a is None and b is None:
            return super().__lt__(other)
        if a is None:
            return False
        if b is None:
            return True
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)
