# data/ —— 本地数据集目录（不入 git）

本目录存放训练用的数据集本体，体积约 7.8 G，**不随仓库提交**（见根目录 `.gitignore`）。
目录内自带一份数据集 yaml（`MyShip/mydata.yaml`、`ship/data.yaml`）作为「拿到数据集就能直接跑」的本地副本；
**本项目训练使用的权威配置在 [`../data_cfg/`](../data_cfg/)**，请用那些文件。

## 期望的目录结构

```
data/
├─ README.md
├─ MyShip/                      # 自采船舶数据集（.bmp，677 张标注）
│  ├─ mydata.yaml               # 本地副本，权威配置见 data_cfg/our_ships_data.yaml
│  ├─ train/{images,labels}/
│  ├─ valid/{images,labels}/
│  └─ test/{images,labels}/
└─ ship/                        # Roboflow 导出版（ship-hgewo v1, CC BY 4.0）
   ├─ data.yaml                 # 本地副本，权威配置见 data_cfg/roboflow_ships_data.yaml
   ├─ train/{images,labels}/
   ├─ valid/{images,labels}/
   └─ test/{images,labels}/
```

## 换机器后如何准备

1. 把数据集放到本目录，按上面的结构摆好（`data/MyShip`、`data/ship`）。
2. 确认配置指向正确：`data_cfg/our_ships_data.yaml` 的 `path: ../data/MyShip`，
   `data_cfg/roboflow_ships_data.yaml` 的 `path: ../data/ship`（相对 `data_cfg/` 解析）。
3. 校验数据集：

   ```bash
   python training/check_dataset.py --data data_cfg/our_ships_data.yaml
   ```

## 数据来源与许可

- `MyShip/`：自采船舶数据集。
- `ship/`：Roboflow Universe 项目 [ship-hgewo v1](https://universe.roboflow.com/test-jxt1e/ship-hgewo/dataset/1)，许可证 **CC BY 4.0**，
  再分发或发表成果时需注明出处。
