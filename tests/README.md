# tests/

pytest 测试目录。运行：

```bash
python -m pip install -r requirements/requirements.txt pytest
python -m pytest tests/ -v
```

| 文件 | 覆盖内容 |
|---|---|
| `test_delivery.py` | 界面点击到 SQLite、分割与检测权重、AIS、硬件、视频、预警、CSV、存储切换及验收脚本退出码。需项目模型和样图，见[验收说明](../ACCEPTANCE.md) |
| `conftest.py` | 把项目根加入 `sys.path` |
| `test_params_parser.py` | 相机内参矩阵、投影/反投影互逆、参数合法性校验（纯几何单测，无需 GPU） |
| `test_ocr_integration.py` | RapidOCR 端到端识别（缺模型/依赖时自动跳过） |
| `test_ocr_performance.py` | 单帧 OCR 延迟基准 |

依赖缺失（`cv2` / `rapidocr_onnxruntime`）或缺少 `assets/ocr_models/onnx` 模型时，
相关用例会自动 `skip`，不影响其他用例。
