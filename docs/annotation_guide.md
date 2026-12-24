# 装甲板数据集标注规范与来源说明

## 一、数据来源与合规边界

本项目装甲板图片来源：

- **香港科技大学 ENTERPRIZE 战队 RM2025 雷达站开源数据集**（MIT 许可证）
- GitHub 仓库：<https://github.com/hkustenterprize/RM2025-Radar-Algorithm>
- 数据集下载（SharePoint，提取密码 `987654321`）：<https://hkustconnect-my.sharepoint.com/:f:/g/personal/zguobd_connect_ust_hk/EvYDNGry-DBBjr9eSzpacGcBPlSS7KpMZmSE3KGzeJMJKw>
- 第一视角视频（同密码）：<https://hkustconnect-my.sharepoint.com/:f:/g/personal/zguobd_connect_ust_hk/Em-C9pLwhhtJnkbOREwY9C0B37jB_n-zCewAGKSgpXGVSQ?e=MwoMSc>

**使用原则**：

1. 使用其公开的**图片**作为采集素材，把源标签按类别映射为本项目两类作为**预标注**，再由本人用 LabelImg 逐张核对、修正框位与颜色后形成最终标注；不使用其任何已训练好的装甲板权重。
2. 微调起点固定为官方 COCO 预训练权重 `weights/yolov8n.pt`，满足「不得使用他人训练完成的装甲板模型权重」的要求。
3. 引用时注明：图片素材来源于香港科技大学 ENTERPRIZE 战队 RoboMaster 2025 雷达站算法开源项目（MIT），本项目在其基础上重新整理并按两类体系独立标注。
4. 原始图片存放于 `datasets/armor/raw/enterprize/`，标注样例与参考图存放于 `datasets/armor/reference/`，均不进入 Git 仓库；纳入版本管理的只有标签 `.txt`、划分脚本与文档。

## 二、源数据集标签对照

本次下载的 `RM2025-Armor-Public-Dataset.zip` 实测包含 **1499 张图片 + 1498 个 YOLO 标签**（总计 2400 个源框），其标签定义为：

| 源标签 | 含义 | 本项目处理 |
| --- | --- | --- |
| `0` | 死亡状态装甲板（灯条熄灭） | **不标注**（可作为负样本 rejected，不进训练集） |
| `1` | 红色灯条装甲板 | 重新标注为 `0 = red_armor` |
| `2` | 蓝色灯条装甲板 | 重新标注为 `1 = blue_armor` |

本项目 `configs/data.yaml` 类别定义：

```yaml
nc: 2
names: [red_armor, blue_armor]
```

## 三、标注规范（LabelImg，YOLO 格式）

1. **框选边界**：紧贴两根灯条整体外沿（含灯条之间的装甲板底板），不要把两根灯条分成两个框，也不要只框单根灯条。
2. **类别键位**：`0 = red_armor`，`1 = blue_armor`；以灯条实际发光颜色为准，强光下泛白的灯条结合底板与上下文判断。
3. **不标注的情形**：
   - 灯条熄灭 / 死亡状态装甲板；
   - 遮挡超过一半、仅剩零星像素无法辨认；
   - 严重过曝或运动模糊导致颜色无法判定；
   - 画面中的红色/蓝色指示灯、灯牌、屏幕反光等非装甲板物体（作为困难负样本留空即可）。
4. **标签格式**：每张图对应同名 `.txt`，每行 `类别 x_center y_center width height`，后四项归一化到 `[0, 1]`，类别为 `0` 或 `1`。
5. **划分比例**：按 7:2:1 随机划分 `train / val / test`，同一场景的连续帧尽量打散，避免相邻帧同时落入 train 与 val 造成虚高。

## 四、整理流程与当前状态

```text
datasets/armor/raw/enterprize/RM2025-Armor-Public-Dataset/  ← 开源原始图片+源标签（不入库）
datasets/armor/raw/enterprize/manual/                       ← 战队提供的 2 张实物照片（裁黑边后）
        │  scripts/split_dataset.py：类别映射 + 剔除死亡状态/无标注 + 7:2:1 划分
        ▼
datasets/armor/images/{train,val,test}/   ← 划分后的图片（不入库）
datasets/armor/labels/{train,val,test}/   ← 预标注标签，需 LabelImg 人工核对修正（入库）
        │
        ▼
configs/data.yaml  →  weights/best.pt（从官方 yolov8n.pt 微调得到）
```

实测划分结果（seed=42，7:2:1）：

| 划分 | 图片数 | red_armor 框 | blue_armor 框 | 说明 |
| --- | ---: | ---: | ---: | --- |
| train | 970 | 926 | 628 | 含 2 张战队实物图（已补标）及人工核对修正的 12 个漏框、1 处类别 |
| val | 276 | 230 | 197 | |
| test | 139 | 119 | 92 | |
| 合计 | 1385 | 1275 | 917 | 共 2192 框；源标签死亡状态 220 框、116 张纯负样本已剔除 |

**人工核对步骤（推荐：本地 Web 标注器）**：

本机 Qt5 图形栈与 PyQt5 不兼容（LabelImg 启动时 `QApplication` 触发 `0xC0000005` 崩溃），因此提供零 Qt 依赖的本地标注器，直接读写 YOLO `.txt`：

```powershell
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\scripts\annotator_server.py"
```

该命令会占用当前终端（服务常驻），停止时在终端按 `Ctrl + C`；也可另开一个 VS Code 集成终端运行。启动后浏览器打开 <http://127.0.0.1:8765>（或让 WorkBuddy 在右侧预览面板打开该地址），选择划分（train / val / test）即可核对已有预标注框；「筛选 → 仅待补标(空标签)」可快速定位未标注图片。快捷键：`1`/`2` 选类或改选中框类别、`A`/`D` 切图、`Delete` 删除选中框、`Ctrl+S` 保存（切图自动保存）。

**备选：LabelImg 桌面版**（若在其他兼容 Qt5 的机器上使用）：

0. 在 VS Code 集成终端（PowerShell）一条命令启动，直接指定图片目录、类别列表和标签保存目录：

   ```powershell
   & "D:\kaohe\.venv\Scripts\labelImg.exe" "D:\kaohe\datasets\armor\images\train" "D:\kaohe\configs\classes.txt" "D:\kaohe\datasets\armor\labels\train"
   ```

   val / test 把两个目录名换成 `val` / `test` 即可。启动后确认工具栏格式为 **YOLO**（不是 PascalVOC）。

1. 打开 LabelImg → `Open Dir` 选 `datasets/armor/images/train` → `Change Save Dir` 选 `datasets/armor/labels/train`；val、test 同理。
2. 逐张核对预标注框：颜色是否正确、框是否紧贴两根灯条整体外沿、死亡状态是否被误标；按需要拖动框或改类别。
3. 重点补标 `team_blue_0001.jpg`（蓝色灯条整车）与 `team_red_0001.jpg`（红色灯条特写），这两张当前为空标签。
4. 核对完成后运行 `scripts/check_labels.py`，确认 0 错误、0 空标签，再运行 `scripts/visualize_labels.py` 抽查。

辅助脚本：

- `scripts/split_dataset.py`：源标签类别映射 + 按 7:2:1 划分（支持 `--keep-negative` 保留纯负样本）
- `scripts/check_labels.py`：校验标签格式、类别编号、图片与标签一一对应
- `scripts/visualize_labels.py`：把标注框画回图片，人工抽查（红框=red_armor，蓝框=blue_armor）

## 五、引用与声明

若本项目文档或报告引用了 ENTERPRIZE 的标注样例图/训练配置，请注明：

> 参考：香港科技大学 ENTERPRIZE 战队 RoboMaster 2025 雷达站算法开源项目（MIT License），<https://github.com/hkustenterprize/RM2025-Radar-Algorithm>
