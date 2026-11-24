# tools/

一次性工具与整理脚本（**不属于运行时**，主程序不会引用这里）。

| 文件 | 作用 |
|---|---|
| `reorganize.sh` | 项目结构整理：删构建产物、脚本归位、数据归位。`bash tools/reorganize.sh --dry` 可先看动作 |
| `restore_official_ultralytics.sh` | 把 `ultralytics-8.3.163/` 恢复成「官方 v8.3.163 发布内容 + 本地数据」，需要联网 |
| `prepare_ocr_models.py` | 把 `rapidocr-onnxruntime` 包内的 ONNX 模型复制到 `assets/ocr_models/onnx/`，实现离线 OCR |
| `shift_ais_time.py` | AIS CSV 时间整体平移（修正两路时钟的系统性偏移）。**路径需自行修改后使用** |
| `generate_tech_doc.py` | 生成技术文档（docx） |

## 整理脚本做了什么

`reorganize.sh` 是幂等的，重复执行不会出错：

1. 删除可再生产物：`build/`、`dist/`、`scratch/`、`.idea/`、所有 `__pycache__/`、`ocr_debug.log`、`Core/ocr_debug_output/`
2. 脚本归位：`scripts/*` → `tools/` 与 `packaging/`，被 `training/`、`tests/` 取代的旧脚本删除
3. 文档归档：`20260511暂未修改问题汇总/` → `docs/问题汇总/`
4. 数据与训练输出归位到 `ultralytics-8.3.163/`（数据集 → `datasets/`，训练输出 → `runs/detect/`）

**不会动**：`Core/`、`UI/`、`assets/`、`best.pt`、`data/`、`logs/`、`docs/`、`.venv/`、
`datasets/*.yaml`、`ultralytics-8.3.163/ultralytics`（库源码）、`ultralytics-8.3.163/datasets`（数据）。

## 恢复官方 ultralytics

`ultralytics-8.3.163/` 里的 `ultralytics/` 应与官方 tag `v8.3.163` 一致；本地数据（`datasets/`、`runs/`）保留不动。

```bash
bash tools/restore_official_ultralytics.sh --check   # 只比对差异
bash tools/restore_official_ultralytics.sh           # 恢复（会先备份当前库目录）
bash tools/restore_official_ultralytics.sh --keep-datasets   # 保留上游全部数据集 yaml
```

脚本会：备份当前 `ultralytics/` 包 → 下载官方 tarball → 覆盖仓库级文件与库本体 →
按需精简用不到的上游数据集 yaml（coco 等，默认删除，只保留 `boats.yaml`）→ 最后 diff 校验。
自定义配置请放项目自己的 `datasets/` 目录，不要写进库里。
