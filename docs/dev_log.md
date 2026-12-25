# 开发日志

## 2026-12-23（第 1 天）

- **项目**：基于深度学习的 RoboMaster 装甲板识别系统
- **代码仓库**：<https://github.com/dylanpan0420/rm-armor-detector>
- **开发分支**：`develop`（本地路径 `D:\kaohe`）
- **当日进度**：阶段 0「环境搭建与依赖安装」完成，阶段 1「预训练 YOLO 基础推理」待开始

---

## 一、今日完成内容

### 1. 确定总体技术方案

- **技术路线**：Python + PyTorch + Ultralytics YOLOv8n（YOLO Nano 轻量版，加载官方 COCO 预训练权重做迁移学习微调）+ OpenCV USB 摄像头实时推理。
- **类别设计**：`0 = red_armor`、`1 = blue_armor`，由模型输出直接完成红/蓝颜色分类；HSV 仅作为可选复核手段。
- **颜色切换**：不在推理阶段二次训练，通过按选定类别过滤检测结果实现，支持 `R` / `B` / `Tab` 现场切换。
- **目标位置解析**：由检测框计算中心 `(cx, cy)` 及相对画面中心的归一化偏移，画面标注中心十字与像素坐标，预留后续电控接口（本项目不含电控与机械结构）。
- **操作系统**：确认 Windows 即可完成全部任务，无需 Ubuntu。

### 2. 建立项目目录与基础配置

在 `D:\kaohe` 建立 8 个一级目录：`configs/`、`datasets/armor/{raw,images,labels}/{train,val,test}`、`src/`、`scripts/`、`weights/`、`runs/detect/`、`results/{compare,scenarios}/`、`docs/`。

关键配置文件：

- `configs/data.yaml`：`path: D:/kaohe/datasets/armor`，`nc: 2`，`names: [red_armor, blue_armor]`
- `requirements.txt`：torch、torchvision、ultralytics、opencv-python、numpy、matplotlib、pandas、pillow、labelimg
- `docs/progress.html`：右侧预览面板使用的 8 阶段进度页，阶段状态随开发进度更新

> 路径说明：原目录名为中文「考核」，因 Windows 下 OpenCV 对非 ASCII 路径可能读图失败，已迁移至纯英文 `D:\kaohe`，并同步更新 `data.yaml` 中的 path。

### 3. 搭建深度学习环境（阶段 0 核心）

机器硬件：**NVIDIA GeForce RTX 5060 Laptop GPU（8 GB，驱动 591.86）**，系统 Python 3.13 / 3.14。

虚拟环境位于 VS Code 当前项目环境 `D:\kaohe\.venv`（Python 3.14.7）。已安装并验证：

| 组件            | 版本 / 状态                                                 |
| ------------- | ------------------------------------------------------- |
| PyTorch       | `2.11.0+cu128`                                          |
| torchvision   | `0.26.0+cu128`                                          |
| CUDA          | `torch.cuda.is_available() == True`，RTX 5060 Laptop GPU |
| ultralytics   | `8.4.253`                                               |
| opencv-python | `5.1.0`                                                 |
| labelImg      | `1.8.6`                                                 |
| 官方预训练权重       | `D:\kaohe\weights\yolov8n.pt`（6.3 MB，COCO 权重）           |

端到端验证：YOLO 加载 `yolov8n.pt` 并完成 GPU 推理，通过。

### 4. 完整性检查与编码修复

- 新增 `scripts/check_project.py`，一键检查 7 项：目录骨架、关键文件、`data.yaml` 路径与类别、依赖导入、CUDA 可用性、YOLO 权重加载与推理、解释器路径。**7 项全部 PASS**。
- 运行指令：`& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\scripts\check_project.py"`
- 修复 Windows 终端 GBK 与 UTF-8 不一致导致的中文乱码：脚本内置控制台代码页切换（65001），并为项目内所有含中文的文本文件统一补 UTF-8 BOM，VS Code 设置建议 `files.encoding = utf8`。
- 新增 `scripts/download_torch.py`（16 线程分段下载 + 断点续传），用于解决大体积 wheel 官方源下载过慢问题。

### 5. 建立 Git 版本管理与线上仓库

- 初始化本地仓库并按考核规范设置：默认分支 `master` 保持未出生（不作开发分支），所有开发在 `develop` 分支进行。
- 编写 `.gitignore`，排除 `.venv/`、`*.whl`、`*.parts/`、`weights/yolov8n.pt`、`runs/` 与数据集原始图片；源码、配置、文档与标签 `.txt` 纳入版本管理。
- 关联公开 GitHub 仓库：`https://github.com/dylanpan0420/rm-armor-detector.git`，`develop` 分支已推送并建立跟踪。
- 首个提交：`047ab46 init: 项目骨架、环境配置与完整性检查脚本`（20 个文件）。

---

## 二、遇到的问题与解决方案

| 问题                                                                    | 原因                                        | 解决方式                                                                             |
| --------------------------------------------------------------------- | ----------------------------------------- | -------------------------------------------------------------------------------- |
| cu132 安装速度仅 8.9 kB/s、频繁超时                                             | CUDA 13.2 依赖托管在 `pypi.nvidia.com`，国内直连不稳定 | 改用 **cu128**，其 `nvidia-*-cu12` 依赖在 PyPI 主站，可走阿里云镜像                               |
| PyTorch 2.77 GB 主包单线程仅 98 kB/s                                        | `download.pytorch.org` 海外单线程限速            | 编写 16 线程分段下载脚本，提速至平均 2.4 MB/s，18.8 分钟下完；SHA256 与官方一致（`d6c21797...bc411d`），确认合并无损 |
| 清华镜像下载 wheel 返回 403                                                   | 镜像对具体文件直链有限制                              | 统一改用阿里云镜像 `-i https://mirrors.aliyun.com/pypi/simple`                            |
| 推送报 `receiving end does not support this repository's hash algorithm` | GitHub 仓库创建时选用 SHA-256 对象格式，本地默认为 SHA-1   | 本地以 `git init --object-format=sha256 -b develop` 重建，保留原提交信息与提交时间后重新推送成功          |

---

## 三、常用命令备忘

```powershell
# 环境完整性检查
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\scripts\check_project.py"

# 单独验证 GPU
& "D:\kaohe\.venv\Scripts\python.exe" -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 大包 SHA256 校验
Get-FileHash "D:\kaohe\weights\torch-2.11.0+cu128-cp314-cp314-win_amd64.whl" -Algorithm SHA256

# 日常 Git 提交（均在 develop）
git status
git add -A
git commit -m "feat: 具体改动说明"
git push origin develop
```

---

## 四、下一步计划

1. **阶段 1**：编写 `src/demo_pretrained.py`，加载 `yolov8n.pt` 完成单图与 USB 摄像头基础目标检测，验证摄像头通路，输出检测框、类别、置信度与 FPS。
2. **阶段 2~3**：自行采集红/蓝装甲板素材（覆盖远近、角度、光照、遮挡等场景），用 LabelImg 标注 YOLO 格式，按 7:2:1 划分并校验。
3. **阶段 4~5**：基于官方 COCO 权重微调得到自训 `best.pt`，在同一测试集上完成微调前后定量与定性对比。
4. **阶段 6~7**：USB 摄像头实时检测、现场切换红/蓝目标、显示中心坐标，完成多场景测试报告。
5. **验收前**：由 `develop` 合并生成 `main` 分支并设置保护规则，提交仓库链接 `https://github.com/dylanpan0420/rm-armor-detector`。

---

## 2026-12-24（第 2 天）

- **当日进度**：阶段 1「预训练 YOLO 基础推理」完成，累计 2 / 8 阶段完成；下一步为阶段 2「装甲板数据集采集」。
- **代码仓库**：<https://github.com/dylanpan0420/rm-armor-detector>（开发分支 `develop`）

### 完成内容

1. 编写 `src/demo_pretrained.py`：加载官方 COCO 权重 `weights/yolov8n.pt`，支持单图与摄像头实时推理，提供 `--source` / `--conf` / `--imgsz` / `--save` / `--max-frames` / `--no-show` / `--cpu` 参数；画面显示检测框、类别、置信度与 FPS，终端输出每个目标的检测框与中心坐标，并在结束时统计平均推理耗时与 FPS；OpenCV 读存图兼容中文路径，按 `q` 退出、`s` 保存当前帧。
2. 摄像头设备确认：系统存在两路视频设备，`index=0`（HD webcam，最高 1280×720）为笔记本内置摄像头，`index=1`（Full HD webcam，支持 1920×1080）为外接 USB 摄像头；脚本默认 `--source 1`。
3. 实测结果：单图推理检出 `person 0.741`；USB 摄像头 `index=1` 连续 15 帧稳定检出 `laptop 0.57~0.80`，偶发 `bus/tv` 误检，平均推理 43.2 ms（约 23.2 FPS）；对装甲板完全无识别能力，可作为微调前基线对比素材。
4. 工程维护：清理 0 字节遗留文件 `src/demopretrain.py`；修复 VS Code Pylance 对依赖导入误报（`.vscode/settings.json` 指向项目 `.venv`，属本地配置不入库）；`.gitignore` 排除 `results/scenarios/*.jpg` 等测试截图，避免含人像的调试图进入公开仓库；同步更新阶段进度页 `docs/progress.html`。

### 阶段 1 运行命令

```powershell
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\src\demo_pretrained.py" --source 1
```

---

## 2026-12-24 晚间（第 2 天续）

- **当日进度**：阶段 2「装甲板数据集采集」与阶段 3「标注与 YOLO 格式数据集制作」完成，累计 4 / 8 阶段；今日进度到此暂停，下一步为阶段 4「迁移学习微调」。
- **代码仓库**：<https://github.com/dylanpan0420/rm-armor-detector>（开发分支 `develop`）

### 完成内容

1. **数据来源与合规边界**：选用香港科技大学 ENTERPRIZE 战队 RM2025 开源数据集 `RM2025-Armor-Public-Dataset.zip`（83 MB，实测 1499 张图片 + 1498 个源标签、2400 个框），另加入战队提供的 2 张实物照片（裁除手机截图黑边后存于 `raw\enterprize\manual`）。仅使用公开图片并以预标注 + 人工核对方式自主整理标签；不照搬其标签体系作为最终成果，不使用任何他人已训练的装甲板权重，微调一律从官方 COCO `yolov8n.pt` 起步。来源声明与标注规范见 `docs\annotation_guide.md`。
2. **标签映射与 7:2:1 划分**：编写 `scripts\split_dataset.py`，源 `1→0 red_armor`、`2→1 blue_armor`，剔除死亡状态 220 框与 116 张纯负样本图（seed=42），产出 train 970 / val 276 / test 139；另编写 `scripts\check_labels.py`、`scripts\visualize_labels.py` 用于格式校验与标注抽查。
3. **LabelImg 启动失败与替代方案**：在本机 Python 3.14 原环境与新建的 Python 3.11 独立环境中，PyQt5 的 `QApplication([])` 均触发 `0xC0000005` 崩溃（Qt5 与系统图形栈不兼容，与 Python 版本无关），桌面版 LabelImg 无法启动。改为编写零 Qt 依赖的本地 Web 标注器 `scripts\annotator_server.py` + `scripts\annotator.html`（`http://127.0.0.1:8765`，纯标准库，直接读写 YOLO `.txt`，支持预标注核对、画框、改类、删除、空标签筛选与切图自动保存），已在右侧预览面板打开并完成核对工作。
4. **人工核对与补标**：通过本地标注器逐张核对 1385 张图，共修正 11 个标签文件——补出 12 个漏标框（9 张图）、修正 1 处类别错标（`train/1402.txt` 由 `1` 改为 `0`），并补标 2 张战队实物图（`team_blue_0001.jpg` 2 个蓝框、`team_red_0001.jpg` 1 个红框）。
5. **漏标/错标专项审核**：对颜色统计、框内颜色一致性、框外成对竖直灯条与被剔除负样本做了交叉筛查。自动筛查中 47 处颜色告警、31 处框外灯条候选与 9 张被剔除图的亮条形状，经拼图目视核对均为橙红灯条 / 场地紫光装饰 / 死亡状态装甲板所致误报；但人工核对仍补出了 12 个自动筛查未检出的漏框，说明逐张人工核对不可省略。核对拼图保存在本地 `results\compare\`（由 `.gitignore` 排除，不入库）。
6. **最终数据集统计**（`check_labels.py` 校验通过，0 空标签、0 格式异常）：

| 划分 | 图片数 | 标注框 | red_armor | blue_armor | 空标签 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 970 | 1554 | 926 | 628 | 0 |
| val | 276 | 427 | 230 | 197 | 0 |
| test | 139 | 211 | 119 | 92 | 0 |
| **合计** | **1385** | **2192** | **1275** | **917** | **0** |

### 常用命令

```powershell
# 启动本地 Web 标注器（Linux/Windows 统一用项目虚拟环境）
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\scripts\annotator_server.py"

# 标签校验与标注抽查
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\scripts\check_labels.py"
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\scripts\visualize_labels.py" --split train --num 12
```

### 本节 Git 提交

```text
021381d feat: 本地 Web YOLO 标注核对工具（兼容预标注与补标）
（随后一条 data: 提交记录人工核对修正的 11 个标签文件与当日日志）
```

### 下一步计划

1. **阶段 4**：编写 `src\train.py`，基于官方 `weights/yolov8n.pt` 在自建数据集上微调，保存自训 `weights/best.pt` 及训练曲线、混淆矩阵、PR 曲线，并写 `docs/training_log.md`。
2. **阶段 5**：在同一 `test` 集上用 `yolov8n.pt` 与 `best.pt` 做定量（mAP50/Precision/Recall/FPS）与定性（并排检测图）对比。
3. **阶段 6~7**：USB 摄像头（`index=1`）实时检测、现场切换红/蓝目标、显示中心坐标，完成多场景测试报告与 README。
4. **验收前**：由 `develop` 合并生成 `main` 分支并设置保护规则，提交仓库链接 <https://github.com/dylanpan0420/rm-armor-detector>。

---

## 2026-12-25（第 3 天）

- **当日进度**：阶段 4「迁移学习微调」与阶段 5「微调前后效果对比」完成，累计 6 / 8 阶段；下一步为阶段 6「USB 摄像头实时识别系统」。
- **代码仓库**：<https://github.com/dylanpan0420/rm-armor-detector>（开发分支 `develop`）

### 阶段 4：迁移学习微调

1. 编写 `src/train.py`：仅从官方 COCO 权重 `weights/yolov8n.pt` 起步（不使用任何他人装甲板权重），参数 `epochs=100 / patience=20 / imgsz=640 / batch=16 / lr0=0.01 / cos_lr / mosaic=0.5 / hsv_h=0.005`；其中 `hsv_h=0.005` 用于几乎不扰动色相，防止颜色增强把红/蓝装甲板标签互相翻转。训练输出强制落在 `D:\kaohe\runs\detect\armor_v8n`，结束后显式在 val 集评估并把最优权重复制到 `weights\best.pt`，同时自动写出 `docs/training_log.md`。
2. 后台训练历时 662.2 秒（11.0 分钟），实际跑 91 轮触发早停（patience=20）。val 集最优指标：Precision=0.9610、Recall=0.9214、mAP50=0.9719、mAP50-95=0.6982；分类别 `red_armor` P=0.951/R=0.909/mAP50=0.968，`blue_armor` P=0.972/R=0.934/mAP50=0.976。
3. 产物：`weights/best.pt`（6.3 MB）、`runs/detect/armor_v8n/results.svg`、`confusion_matrix.svg`、`BoxPR_curve.svg`、`results.csv`、`args.yaml` 与各批次预测图。修正 `src/train.py` 中 `model.val()` 未指定 `project` 导致验证结果落到工作区的问题，并修正训练记录中的图表扩展名（本机 Ultralytics 8.4.253 输出 `.svg`）。

### 阶段 5：微调前后效果对比

编写 `src/eval_compare.py`，在同一 test 集（139 图 / 211 框）评估微调前 `yolov8n.pt` 与微调后 `best.pt`，并挑选同时含红/蓝两类的 4 张图生成并排检测效果对比图。

| 模型 | Precision | Recall | mAP50 | mAP50-95 | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 微调前（COCO `yolov8n.pt`） | 0.0080 | 0.0336 | 0.0022 | 0.0005 | 160.8 |
| 微调后（自训 `best.pt`） | 0.9343 | 0.9413 | 0.9707 | 0.7159 | 274.9 |

定性结果：`before_after.jpg` 中微调前模型仅输出 `person` / `truck` 等 COCO 误检，微调后能稳定框出红/蓝装甲板并给出类别与置信度；自训模型后处理更快，整体 FPS 反而更高。定量表存 `results/compare/metrics_compare.csv`，对比图存 `results/compare/before_after.jpg`。同样把 `eval_compare.py` 的 `model.val()` 输出固定到 `D:\kaohe\runs\detect`。

### 常用命令

```powershell
# 微调（复现当前最优权重）
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\src\train.py" --epochs 100 --imgsz 640 --batch 16 --patience 20 --name armor_v8n

# 微调前后对比
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\src\eval_compare.py"
```

### 下一步计划

1. **阶段 6**：编写 `src\detect_realtime.py`，加载 `weights\best.pt` 调用 USB 摄像头（`index=1`）实时检测，显示框、类别、置信度、中心坐标与 FPS，支持按键切换锁定红/蓝目标。
2. **阶段 7**：多场景测试（近/远、强光/暗光、复杂背景、颜色混排、运动模糊）并撰写 `docs\test_report.md`。
3. **验收前**：完善 `README.md`，由 `develop` 合并生成 `main` 分支并设置保护规则。

---

## 2026-12-25 晚间：补充评分要求与数字识别可行性核查

考核方补充了加分项（最高额外 20 分）与最终提交材料 8 项，已同步到 `docs\progress.html`。

### 加分项拆解

1. **装甲板数字识别（10 分）**：数字区域提取 + 独立分类模型或其他合理深度学习方法 + 支持 1~5 等类别 + 与检测结果整合展示。
2. **模型优化与复杂场景适应（5 分）**：针对弱光、遮挡、倾斜做数据增强或模型优化，并给出优化前后性能对比与实测结果。
3. **模型部署与推理优化（5 分）**：尝试 ONNX 等导出方式，优化推理速度，对比优化前后速度与检测效果。

### 数字识别可行性核查结论

- ENTERPRIZE 源标签只含颜色/状态类别（`1→red_armor`、`2→blue_armor`，死亡状态 220 框已剔除），**不含数字标注**。
- 但按现有 2192 个 YOLO 框裁剪装甲板区域后目视核查（拼图 `results\compare\digit_probe.jpg`）：装甲板中央数字 1/2/3/4 在多数图中清晰可读，仅少数帧模糊、过曝或遮挡。
- 因此无需重新采集图片或重画检测框：直接以现有检测框裁剪数字区域，人工快速打数字类别标签（1~5，模糊样本跳过），训练轻量分类模型（如 `YOLOv8n-cls`），再在实时检测中把数字与颜色、置信度、中心坐标整合显示即可。

### 推荐推进顺序

1. 阶段 6 实时检测（基础功能与锁定切换，先跑通并可录演示视频）
2. 加分项 A 数字识别（新建数字分类数据集 + 分类模型 + 结果整合）
3. 加分项 B 复杂场景增强对比、加分项 C ONNX 导出与速度对比
4. 阶段 7 多场景测试报告、README、演示视频、开发总结与答辩材料；验收前 `develop` → `main`

---

## 2026-12-25 晚间续：阶段 6 实时检测系统完成

按「不拘泥于加分项、先把系统本身做扎实」的推进思路，完成 `src\detect_realtime.py`。

1. **功能**：加载 `weights\best.pt`，USB 摄像头 `index=1` 逐帧检测；叠加红/蓝检测框、类别与置信度、中心十字与 `(cx, cy)` 像素坐标、FPS 与推理耗时、当前锁定状态；按键 `R`/`B` 锁定红/蓝、`A`/`Tab` 循环全部→红→蓝、`S` 保存当前帧、`Q` 退出，锁定在推理后处理中过滤。
2. **兼容性预留**：`--calib` 可加载 OpenCV FileStorage 标定 yaml（含 `camera_matrix` 与 `dist_coeffs`），用 `initUndistortRectifyMap + remap` 逐帧去畸变；`np.fromfile + cv2.imdecode / imencode + tofile` 兼容中文路径；支持 `--source` 传图片路径做单图验证。
3. **采集优化**：免驱 USB 摄像头在 YUY2 下 720p 带宽吃紧，显式请求 MJPG 后平均采集耗时明显下降；同时统计采集与推理耗时便于定位瓶颈。
4. **验证结果**：
   - 单图 `0950.jpg`：`red_armor 0.851 @(1175,316)`、`blue_armor 0.764 @(284,194)`、`red_armor 0.346 @(884,320)`；`--lock red` 后仅保留两个红色目标，绘制效果见 `results\scenarios\armor_image_result.jpg`（本地留存）。
   - USB 摄像头 20 帧：1280×720 MJPG，平均采集 59.3 ms、推理 29.0 ms（34.5 FPS 推理）、端到端 9.1 FPS；当前视野无装甲板故未检出，通路正常。
5. 阶段进度更新为 **7 / 8 已完成**，下一步为阶段 7（多场景测试与报告）及后续材料整理；加分项按实际可行性自然融入，不逐项硬凑。

```powershell
# 启动实时检测（q 退出，r/b 锁色，s 保存帧）
& "D:\kaohe\.venv\Scripts\python.exe" -X utf8 "D:\kaohe\src\detect_realtime.py"
```

---

## 2026-12-25 晚间：摄像头索引更正（重要）

现场核查发现当前检测窗口所用并非目标 USB 相机。用 OpenCV 分别打开 `index=0` 与 `index=1`（DSHOW / MSMF 两种后端均测），在 MJPG 下两路都可设为 1280×720，随后各抓一帧目视对照（`results\compare\cam_probe_DSHOW_0.jpg` / `cam_probe_DSHOW_1.jpg`，本地留存）：

- `index=0`：广角、边缘桶形弯曲明显，与任务指定的外接 USB 广角相机（边缘桶形弯曲）一致；
- `index=1`：视角较平、畸变小，为笔记本内置摄像头。

因此阶段 1 按「HD webcam / Full HD webcam 名称与最大分辨率」推断出的 `index=1=USB` **有误，现予作废**。已将 `src\detect_realtime.py` 与 `src\demo_pretrained.py` 的默认 `--source` 统一改为 `0`，并同步修正 `docs\progress.html`。后续所有 USB 摄像头实测与演示视频均以 `index=0` 为准。

---

## 2026-12-25 晚间：全屏演示图页（无实物装甲板时的演示方案）

现场最初使用带白描边的示意图而非真实发光灯条，放远后检出失败，属于测试对象与训练数据域不匹配。为便于用 USB 相机对着屏幕做实时演示，构建 `demo\index.html`：

1. `scripts/select_demo_images.py` 对 train/val 共 1246 张图用 `best.pt`（imgsz=960, conf=0.5）筛选，870 张合格，目视复核 24 张候选拼图（`results\compare\demo_candidates.jpg`，本地留存）。
2. `scripts/build_demo_slides.py` 从中选定 10 张真实赛场装甲板图（红 4 / 蓝 4 / 红蓝同框 2，数字覆盖 1~4），按 YOLO 框并集裁掉无关边缘、等比居中到 1920×1080 纯黑底，存 `demo\slides\`，生成 `demo\slides.json` 与 `demo\preview.jpg`。
3. `demo\index.html` 纯黑全屏自动轮播（6 秒/张），默认隐藏 HUD 避免文字干扰相机画面；`Space` 暂停、`←/→` 切图、`-/=`/滚轮缩放（100%/75%/55%/40%/28%）模拟由近及远、`1~9,0` 直跳、`H` 显隐提示、`F` 全屏、`R` 复位。数据内嵌避免本地 file:// 的 fetch 限制。
4. 检出稳定性验证（`weights/best.pt`, imgsz=960, conf=0.15）：10 张在 100% 与 55% 档全部检出；28% 档 9/10 检出（最低置信度 0.70~0.86），仅 `blue_01_1369` 漏检后已替换为近远均稳的 `val/0862`（数字 2）。
5. 同步 `docs\progress.html` 阶段 6 说明；未改动检测权重，未重训。

---

## 2026-12-25 晚间：USB 相机曝光锁定（放远亮度抬升）

现场测试发现 USB 相机放远时画面亮度变高。成因是自动曝光（AE）按画面平均亮度调增益：目标变小、取景内容占比变化后 AE 抬升曝光，导致背景与灯条一起发白、对比度下降，远处目标反而更难检出。

用 `scripts/probe_camera_controls.py` 对 `index=0` 在 DSHOW / MSMF 下逐项实测（抓帧对照 `results\scenarios\probe_DSHOW_exp_-4.jpg` / `probe_DSHOW_exp_2.jpg`，本地留存）：

- **DSHOW 下 `CAP_PROP_EXPOSURE` 真实可控**：`-6` 平均亮度 61.2、`-4` 为 118.2、`-2` 为 191.8、`0` 为 193.4、`2` 为 204.1（整屏发白）；`0` 以上 set 被钳制。
- `CAP_PROP_AUTO_EXPOSURE` 读回恒为 -1（不支持查询），但设 `0.75` 与 `0.25` 时画面亮度确有变化，对应手动/自动模式。
- `CAP_PROP_BRIGHTNESS` 是软件级线性拉伸（0→mean 29.9，100→94.5），不适合用于锁曝光；`GAIN` 与 AE 联动；MSMF 后端下 `EXPOSURE` 设置不生效，因此采集后端固定为 DSHOW。

`src\detect_realtime.py` 改动：

1. 新增 `--backend`（默认 `dshow`）、`--auto-exposure`（默认关闭=锁手动）、`--exposure`（默认 `-4.0`）、`--auto-wb`（默认关闭）、`--wb-temp`（默认 `4600`）、`--gain` / `--brightness` 可选。
2. `configure_camera()` 在打开后先设 MJPG/分辨率再锁曝光与白平衡，读取 6 帧等待 ISP 收敛并打印实际读回值。
3. HUD 第二行新增实时亮度均值 `luma`，现场放远时可直接观察亮度是否仍漂移。

实测 24 帧烟雾测试通过：`backend=dshow | auto_exp=False | exp=-4.0 | auto_wb=False | wb_temp=4600.0`，平均采集 79.8 ms、推理 29.7 ms（33.7 FPS）。未改动检测权重。

---

## 2026-12-25 晚间：多帧时序稳定（抑制误检与漏检）

现场实时检测出现识别错误与漏识别。误检多为单帧偶发（屏幕摩尔纹、键帽 RGB 背光或画面边缘红蓝色块），漏检多为远距目标置信度在阈值附近抖动导致忽有忽无。统计 2192 个标注框的 w/h 分布为 p1=0.26、p50=0.74、p99=2.10，范围很宽（倾斜装甲板可呈竖框），因此不做激进宽高比硬过滤，改用时序信息。

`src\detect_realtime.py` 新增 `TemporalStabilizer`：

- 轨迹匹配：同类别且 IoU ≥ `--stab-iou`（默认 0.15），窗口 `--stab-window=6` 帧；
- 确认输出：新轨迹须连续命中 `--stab-hits=2` 帧才显示，滤掉单帧误检；
- 迟滞续命：已确认轨迹允许 `--hold-ratio=0.55` 倍阈值（默认 0.0825）的低置信度候选续命，容忍 1 帧漏检，缓解远处闪断；
- 坐标平滑：匹配框按 `--stab-smooth=0.45` 做 EMA，中心坐标与检测框更稳；切换锁定颜色时 `reset()` 清轨迹；
- HUD 显示 `stab: on/off`，提供 `--no-stabilize` 做 A/B 对比。

逻辑测试：单帧误检被过滤、真目标低置信度帧被续命、持续两帧以上的误检仍会输出（避免压掉真目标）；单图 `0950.jpg` 回归检出 red 0.837 / blue 0.746 / red 0.597。未改动检测权重，后续依据按 `S` 保存的具体错例帧再做针对性调优。

---

## 2026-12-25 晚间：基于现场保存帧定位误检/漏检并新增 ROI 检测

通过按键 `S` 保存了 11 帧现场画面（`results\scenarios\armor_cam_17982074*.jpg` ~ `17982076*.jpg`，本地留存；拼图 `saved_frames_grid.jpg`）。逐帧分析：

- **真目标检出正常**：屏幕中蓝色装甲板多次正确检出（`blue_armor 0.73 / 0.56 / 0.45` 等）；
- **误检来源**：桌面耳机与白色充电线被误判为 `red_armor 0.54~0.66`，屏幕内 WorkBuddy 界面图标/耳机小图也被误判；低阈值 `conf=0.15` 把外围红蓝色块全部放行；
- **漏检来源**：屏幕亮度过高导致大面积白色饱和、红蓝灯条被冲淡；同时屏幕上混排着白色顶栏、聊天小窗与任务栏；全画面推理时目标像素占比小。

`src\detect_realtime.py` 新增 `--roi x1,y1,x2,y2`（归一化 0~1 或像素）+ `--show-roi` 校准绿框：仅在 ROI 内推理，框坐标平移回整帧，HUD 的 `luma` 同步反映 ROI 亮度。既排除外围误检，又等效放大目标（远距检出随之改善）。

离线对照验证（去 HUD 后重跑）：
- `1798207478`：全画面仅 `red_armor 0.66`（耳机误检）；ROI `(0.30,0.20,0.62,0.62)` 下改为 `blue_armor 0.82`（真目标）；
- `1798207618`：全画面 0 检出；ROI `(0.22,0.22,0.60,0.65)` 下检出 `red_armor 0.57`（真目标）。

现场配合建议：演示页单独浏览器全屏（避免嵌在 WorkBuddy 界面中）、屏幕亮度调至 50~60%、关闭键盘 RGB 背光、曝光试 `--exposure -5`、阈值试 `--conf 0.25`。未改动检测权重。

---

## 2026-12-25 收尾：今日进度暂停（第 3 天总结）

今日到此暂停。全天从「训练」推进到「USB 现场实时检测与调试」，阶段进度 **7 / 8 已完成**，检测权重仍为 `weights\best.pt`（未改动，mAP50=0.9707）。

**今日完成**

1. **阶段 4 迁移学习微调**：`src\train.py` 从官方 COCO `yolov8n.pt` 起步（未用他人装甲板权重），100 轮上限、91 轮早停、耗时 662.2 s；val P=0.9610 / R=0.9214 / mAP50=0.9719 / mAP50-95=0.6982，`hsv_h=0.005` 保护红蓝色相；最优权重复制为 `weights\best.pt`。
2. **阶段 5 微调前后对比**：`src\eval_compare.py` 在同一 test 集（139 图 / 211 框）评估，mAP50 从 0.0022 提升至 0.9707，P/R 从 0.0080/0.0336 提升至 0.9343/0.9413，FPS 274.9；产出 `results\compare\metrics_compare.csv` 与 `before_after.jpg`。
3. **阶段 6 实时检测系统**：`src\detect_realtime.py` 加载自训权重，USB 摄像头实时输出红/蓝框、类别、置信度、中心十字与 `(cx, cy)`、FPS / 推理耗时 / 亮度 `luma`；按键 `R/B/A/Tab` 锁色、`S` 存帧、`Q` 退出，预留 `--calib` 去畸变。
4. **摄像头索引更正**：实测抓帧确认 `index=0` 才是外接广角 USB 相机（桶形畸变明显），`index=1` 为笔记本内置；此前按分辨率推断有误，两脚本默认已改 `0`。
5. **全屏演示图页**：无实物装甲板时，从 ENTERPRIZE 开源数据筛 870 张合格图、选定 10 张真实装甲板照片（红 4 / 蓝 4 / 红蓝同框 2，数字 1~4）制成 `demo\index.html`，纯黑全屏 6 秒轮播、`-/=` 缩放模拟远近、`H` 显隐提示、`F` 全屏；10 张在 100%/55% 档全检出，28% 档 9/10 检出。
6. **现场问题逐项排障**（均未重训权重）：
   - 放远变亮 → 实测 DSHOW 下 `EXPOSURE` 可控，默认锁手动曝光 `-4` 与白平衡 `4600K`；
   - 偶发误检 / 远距漏检 → 新增 `TemporalStabilizer`（6 帧窗口 / 2 帧确认 / 0.55 倍阈值续命 / EMA 平滑）；
   - 基于按 `S` 保存的 11 帧定位误检源（桌面耳机、屏幕 UI）与漏检源（屏幕过曝、目标占比小）→ 新增 `--roi` 限定检测区域 + `--show-roi` 校准，离线对照验证误检帧改检出真目标 `blue 0.82`、漏检帧补回 `red 0.57`。

**现场调试要点（下次继续）**

- 演示页单独浏览器全屏打开，不要嵌在 WorkBuddy 界面中；Windows 屏幕亮度 50~60%，关闭键盘 RGB 背光；
- 推荐命令起点：`--imgsz 960 --conf 0.25 --exposure -5 --roi <校准值> --show-roi`，校准完去掉 `--show-roi`；
- 亮度偏暗退回 `--exposure -4`，远距目标弱可降 `--conf` 至 0.15~0.20。

**下一步（下次开工）**

阶段 7：多场景测试与 `docs\test_report.md`、`README.md`、完整运行演示视频、开发总结与答辩材料；验收前由 `develop` 合并生成 `main`。加分项（数字识别 / 复杂场景优化 / ONNX 部署）按实际时间与实际价值自然融入，不逐项硬凑。

Git：今日所有提交（`2e26b13`、`46d39ea`、`3af31a8`、`e6c307e`、`b3b124a`、`a011c49`、`ece5578`、`24a0385`、`f2059cb`、`5b84bbf`）均已推送 `origin/develop`，本地与远端一致。本机环境代理 `127.0.0.1:64714` 返回 502 时，可清空 `HTTP_PROXY`/`HTTPS_PROXY` 直连推送。
