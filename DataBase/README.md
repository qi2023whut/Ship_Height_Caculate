# DataBase/ —— 项目内数据目录

本目录是**程序运行时所有可写数据的默认落点**（需求："把存储有关的路径都放在项目中"）。
不改动设置页路径时，数据都在这里：

| 子目录 | 内容 | 代码入口 |
|---|---|---|
| `data/` | SQLite 数据库 `ship_measurements.db`（测量记录 / 航迹 / 指标样本 / 超高事件） | `Core/utils/app_paths.py::get_database_path()` |
| `logs/` | 运行日志、调试日志 | `Core/utils/app_paths.py::get_logs_dir()` |
| `exports/` | 导出的 CSV / 报告 | `Core/utils/app_paths.py::get_export_dir()` |
| `ais/` | **手动导入**的 AIS CSV 存放处（程序不预置任何样例 AIS 文件） | `Core/utils/app_paths.py::get_ais_dir()` |

## 覆盖方式

设置页 →「数据与存储」可分别指定数据库文件、日志目录、导出目录；
留空即使用本目录下的默认位置。改过的值写在 `preferences.json` 里，
启动时由 `Core/utils/app_paths.py::apply_path_overrides()` 灌回。

源码态本目录位于仓库根，打包态位于 exe 同级目录。
