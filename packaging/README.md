# Windows 发布与图表检查

使用 Python 3.11 环境安装 `requirements/requirements-build.txt` 后，从仓库根目录执行：

```powershell
./packaging/build_installer.ps1 -Python python -Version 1.0.1
```

安装包需要 Inno Setup。脚本会先生成独立目录中的 EXE，并运行实际图表渲染自检；失败或超时会停止生成安装包。旧发布目录和用户数据库不会被覆盖。

只生成便携版：

```powershell
python -m PyInstaller --distpath dist/release --workpath build/release packaging/ShipHeight.spec
dist/release/ShipHeight/ShipHeight.exe --chart-smoke-test
```

成功时退出码为 0，`smoke-test.log` 包含 `CHART SMOKE PASS`。失败时检查 `smoke-test.log` 与 `DataBase/logs/charts.log`。自检使用临时的内存数据，不读取或修改用户的测量记录。分发时必须保留整个 `ShipHeight` 文件夹，不能仅复制 EXE。

图表修复（2026-12-15）：

- 显式收集 `PyQt5.QtSvg` 与 `mpl_toolkits`，补齐随包 Matplotlib 的导入依赖。
- 直接使用嵌入式 Qt 画布，避免切换全局 pyplot 后端。
- 图表初始化失败时保存完整异常，并在界面显示诊断位置。
- 绝对误差分布使用米制误差，修正原先把相对误差标为米的问题。
- 发布检查覆盖四张有样本数据的图表；回归检查覆盖 100%、125%、150% 界面缩放。

源码验证：

```powershell
python -m pytest tests/test_charts.py tests/test_delivery.py -q
python Core/main/main.py --chart-smoke-test
```
