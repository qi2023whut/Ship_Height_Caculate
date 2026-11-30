# tools/

一次性工具与整理脚本（**不属于运行时**，主程序不会引用这里）。

| 文件 | 作用 |
|---|---|
| `reorganize.sh` | 项目结构整理：删构建产物、脚本归位、数据归位。`bash tools/reorganize.sh --dry` 可先看动作 |
| `restore_official_ultralytics.sh` | 把 `ultralytics-8.3.163/` 恢复成「官方 v8.3.163 发布内容 + 本地数据」，需要联网 |
| `prepare_ocr_models.py` | 把 `rapidocr-onnxruntime` 包内的 ONNX 模型复制到 `assets/ocr_models/onnx/`，实现离线 OCR |
| `shift_ais_time.py` | AIS CSV 时间整体平移（修正两路时钟的系统性偏移）。**路径需自行修改后使用** |
| `generate_tech_doc.py` | 生成技术文档（docx） |

## 验收与自检脚本（可独立运行）

> 这些脚本跑的是**真实依赖**：真实 YOLO 权重、真实 ONNX OCR、真实 SQLite、真实样例视频。
> 全部不依赖 pytest，可直接 `python tools/<脚本>.py` 运行，输出逐项 PASS/FAIL。
> 完整清单与最新结果见 [../README.md](../README.md) §3.12 与 [../docs/验收测试报告.md](../docs/验收测试报告.md)。
> 最近一次全量回归：**22 个计数套件合计 1175 项断言 0 失败**（另 `pytest tests/` 34/34，合计 1209 项），
> 原始记录见 `logs/battery_round19.log`。可用 `run_acceptance_battery.py` 一键复跑全部套件
> （`--log <文件>` 留档、`--only <子串>` 只跑某一套件）。

| 文件 | 作用 | 规模 |
|---|---|---|
| `acceptance_test.py` | 企业验收套件，A~J 十组 | 63 项 |
| `acceptance_chain.py` | 全业务链路端到端（视频 → 检测 → 跟踪 → 轨迹 → ROI → 光流 → 超高 → AIS → MMSI → 预警 → 绘图 → 指标 → 字体） | 47 项 |
| `acceptance_components.py` | 补充组件体检（导出 / 主题 / 打包 / 超分降级 / 增强 / 分割光流 / 缩放） | 57 项 |
| `font_render_audit.py` | 字体渲染体检（真中文 TTF / 不出界 / 不重叠 / 无豆腐块） | 28 项 |
| `verify_functions.py` | 功能正确性独立复算 | 135 项 |
| `verify_intrinsics.py` | 相机内外参独立复算 | 68 项 |
| `verify_measurement.py` | 测高链路端到端自检 | 45 项 |
| `verify_metrics.py` / `verify_metrics_db.py` | 精度统计引擎 / 指标数据库 | 60 / 69 项 |
| `verify_prefs_theme.py` | 偏好持久化 + 主题系统 | 51 项 |
| `verify_alert.py` | 超限预警 + MMSI（邮件章节已于第十八轮整节移除；联系人章节已于第十九轮整节移除） | 78 项 |
| `verify_manual_roi.py` | 手动画框检测（画框 / 清空 / 框内补检 / 坐标换算） | 23 项 |
| `verify_database_track.py` | 数据库与航迹（落库 / 查询 / 筛选 / CSV 导出） | 36 项 |
| `verify_round2_acceptance.py` | 第二轮 19 条需求逐条核验（真实窗口） | 53 项 |
| `verify_round4_acceptance.py` | 第四轮 7 条需求逐条核验（叠加文字不遮挡 / 参考图排除文字 / 航迹不画中画 / 等级列表同步 / 双口径统计 / 结果文字不溢出 / 手动画框只作范围） | 39 项 |
| `verify_round5_acceptance.py` | 第五轮 5 条需求逐条核验（尾迹画在船尾且与框同色 / 标注不遮挡 / 分割器冷却重试与视频墙钟节流 / 两个进度条同源 / 手动画框全链条）+ 第六轮 2 条反馈 + 第七轮 5 条反馈（尾迹锚点落在船尾**底部**且只留一条粗曲线 / 检测框下方不再显示分割等信息 / MMSI·置信度·高度文字不被框遮挡 / 手动画框的范围在画面中**隐形**、只在框内出检测框） | 79 项 |
| `verify_round8_acceptance.py` | 第八轮 3 条需求逐条核验（标注重排版：框外单卡 / 四行分行 / 放大字号 / 半透明底色 / 无模型名 / 相邻卡片不重叠；船尾航迹：船尾贴水面起点 / 与检测框同色 / 可配置滑动窗口只留最新 N 点 / 不做 AIS 门控；去除检测框：画区域 → 彻底去除，自动检测的框也能去掉，画面·面板·计数·尾迹全部同步） | 47 项 |
| `verify_round9_acceptance.py` | 第九轮 4 条需求逐条核验（去掉信息卡右侧绿色状态块 / 检测框线变细 / 尾迹从**检测框顶点**起笔而非中点 / 尾迹改用**独立鲜艳调色板**）+ 真实视频尾迹可见性实测 | 40 项 |
| `verify_round10_acceptance.py` | 第十轮 4 条需求逐条核验（尾迹改**车通道样式的袋状轨迹** / **水线检测重写为「船体结构密度塌陷法」**并独立复算其正确性 / 高度取**改正后**的（分割顶点 → 分割底部·水线）/ **水线 ROI 重锚**在分割出的真实船底上）—— ⚠️ **第十一轮口径下已重述**：尾迹断言改为「点表示」、水线 ROI 改为「锚在检测框底边（ROI-B）」 | 29 项 |
| `verify_round11_acceptance.py` | 第十一轮 4 条需求逐条核验（**两个 ROI**：上沿分割 ROI-A + 下沿水线 ROI-B / 尾迹**回退点表示** / 姿态改正**角点限定在检测框四向扩展范围**（参考图侧用参考图里检出的船框）/ 角点匹配 **暴力 + KNN 比率测试 + RANSAC 几何校验**） | 34 项 |
| `verify_round12_acceptance.py` | 第十八轮「去掉邮箱预警通知」逐条核验（源码无邮件/SMTP 残留 / `Core.alerting` 不再导出 `EmailSettings` / 旧配置里的 email 段被忽略 / 面板无邮件控件 / 第十九轮追加「联系人功能已彻底不存在」/ 预警主流程未受损） | 33 项 |
| `verify_round13_acceptance.py` | **第十九轮 13 条需求逐条核验**（A 联系人已彻底删除 / B 白色高度箭头在亮底上也可见 / C 检测结果每行 3 个数值 / D 用户数据搬进项目内 / E 水线走光流法、图片回退并标注方法 / F 视频链路角点检出并画到当前帧 / G 超高事件检索逻辑 / H `detected_at` 检测时间字段） | 61 项 |
| `run_acceptance_battery.py` | **一键跑完全部 22 个计数套件 + 2 个静态体检**，逐套件打印结果并汇总断言总数 | 22 + 2 套件 |
| `audit_interfaces.py` | 接口静态体检：AST 扫描 `connect()`，比对信号/槽参数个数 | 136 处 connect() |
| `audit_calls.py` | 调用点参数体检：AST 解析 import 关系，判定必填参数是否传齐、有没有多传参数 | 2541 处调用点 |
| `ui_clipping_audit.py` | 界面截字体检（逐标签页 + 多档缩放） | 190 控件 × N 档 |
| `gui_drive.py` | 真实窗口走查：跑完整业务链路并逐页截图 | — |
| `repro_matplotlib_crash.py` | 原生崩溃复现 / 修复验证（`fixcheck` 档、`REPRO_REINTRODUCE_TIGHT_LAYOUT` 反向开关） | — |
| `repro_matplotlib_render.py` | matplotlib 原生崩溃最小复现 | — |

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
