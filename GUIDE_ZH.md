# IPA-LTP：杂波环境下的雷达目标跟踪与多步预测

[English](README.md) | [中文](GUIDE_ZH.md)

本仓库提供 IPA-LTP 的实现，用于已确认雷达航迹的当前位置估计与多步预测。IPA-LTP 将 IMM-PDA 前端与冻结的 InforMTP 预测器连接，通过条件软输入将候选量测转换为位置历史，并将一步预测反馈至下一扫描的关联过程。

## 仓库结构

```text
ipa_ltp/             跟踪、预测与网络实现
checkpoints/         合成数据与 TRACON 冻结模型
configs/             实验与模型配置
scripts/             训练、评价与指标汇总
data/               合成输入与 TRACON 预处理
results/reference/   论文表格中的 IPA-LTP 参考数值
```

## 环境依赖

- Python 3.10
- NumPy 2.0.1
- SciPy 1.15.3
- PyTorch 2.5.1

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

使用 GPU 时，请安装与本机 CUDA 环境匹配的 PyTorch。没有 GPU 时使用 `--device cpu`。

## 数据与预训练模型

合成评价数据位于 `data/`：`ID.npz` 用于主场景、强杂波和漏检实验，`OOD.npz` 用于响应偏移实验，`duration_ood.npz` / `control.npz` 用于持续时间偏移实验及其配对对照。各文件包含参考轨迹和目标源含噪量测；杂波与漏检在评估时生成。

仓库包含两套预训练模型：

| 检查点 | 用途 |
|---|---|
| `checkpoints/synthetic.pth` | 合成数据实验，包括运动分布偏移 |
| `checkpoints/tracon.pth` | TRACON 实验，模型在该数据域独立训练 |

实验配置会自动选择检查点。网络结构与归一化设置见 `configs/model.json`、`configs/tracker.json` 和 `checkpoints/manifest.json`。评估时直接加载冻结权重。

使用 TRACON 时，先下载 [data/tracon/downloads.json](data/tracon/downloads.json) 中列出的五个 NASA 压缩包，放入同一目录，再运行：

```bash
python data/prepare_tracon.py --raw-dir /path/to/nasa_zip_files
```

脚本生成包含 600 条测试片段及合成位置噪声的 `data/TRACON.npz`。数据来源、固定划分和处理步骤见 [TRACON 预处理说明](data/tracon/README.md)。

## 使用流程

以下命令均在仓库根目录执行。

### 1. 运行小样例

```bash
python scripts/evaluate.py --config main --ids 0,2 --realizations 1 --device cpu --output outputs_demo
python scripts/summarize.py outputs_demo/main
```

该命令运行第 0、2 条轨迹，每条使用一次随机实现。预测保存至 `outputs_demo/main/`；第二条命令计算指标并生成 `summary.json`。

### 2. 复现实验

```bash
python scripts/evaluate.py --config main --device cuda
python scripts/summarize.py outputs/main
```

省略 `--ids` 时运行配置对应的全部轨迹，默认每条轨迹五次实现。将两条命令中的 `main` 替换为所需配置：

| 配置 | 实验 |
|---|---|
| `main` | 杂波强度 2，检测概率 1 |
| `clutter5` / `clutter10` | 杂波强度 5 / 10，检测概率 1 |
| `pd09` / `pd08` | 杂波强度 2，检测概率 0.9 / 0.8 |
| `ood_response` | 低机动响应偏移 |
| `ood_duration` / `ood_control` | 高机动持续时间偏移 / 配对对照 |
| `tracon` | 实录 TRACON 参考航迹，叠加合成噪声与杂波 |

杂波强度单位为 10⁻⁹ m⁻²/scan，监视区域固定为 400 km × 400 km。响应偏移与持续时间偏移配置各使用 300 条轨迹；主场景、观测压力和 TRACON 配置使用 600 条轨迹。

例如，准备好 TRACON 数据后运行：

```bash
python scripts/evaluate.py --config tracon --device cuda
python scripts/summarize.py outputs/tracon
```

重复运行时指定新目录，例如 `--output outputs_repeat`，并将统计命令的路径改为 `outputs_repeat/<配置名>`。

### 3. 查看输出

每个实验目录包含：

- `run.json`：实验设置、轨迹范围、模型与数据哈希、软件版本。
- `<轨迹编号>_<实现编号>.npz`：当前位置估计、五步预测、输入历史、参考位置和观测哈希。
- `summary.json`：逐时距原始及有界 RMSE、平均预测 RMSE、轨迹级样本标准差、P99 和持续超限指标。

平均预测 RMSE 为第 1–5 步逐时距 RMSE 的算术平均。汇总时先在轨迹内平均各次实现，再计算轨迹间统计量。`results/reference/` 可用于对照论文表格中的 IPA-LTP 行：

| 参考文件 | 对应论文表格 |
|---|---|
| `main_horizons.json` | 表 III：杂波强度 2、5、10 的逐时距误差 |
| `stress_and_tracon.json` | 表 VII：漏检；表 VIII：运动分布偏移；表 IX：TRACON |

JSON 保留未舍入数值，论文展示舍入后的数值。

## 训练

准备合成训练与验证数据：

```bash
python data/prepare_synthetic.py
python scripts/train.py --config train_synthetic
```

准备脚本生成 4800 条训练轨迹和 600 条验证轨迹，按原噪声构造方式处理，并与论文数据的数组哈希核对。模型输入为 30 个位置增量，解码序列长度为 35。损失计算全部 35 × 2 输出的均方误差：前 30 项为当前位置相对前一含噪位置的修正增量，后 5 项为未来运动增量。

TRACON 使用与评价相同的 NASA 原始压缩包：

```bash
python data/prepare_tracon.py --raw-dir /path/to/archives --split train
python data/prepare_tracon.py --raw-dir /path/to/archives --split validation
python scripts/train.py --config train_tracon
```

| 配置 | 最大轮数 / 早停耐心值 | 学习率 | 梯度裁剪 |
|---|---|---|---|
| `train_synthetic` | 10 / 3 | Adam，前两轮 1e-4，此后每轮减半 | 无 |
| `train_tracon` | 40 / 8 | Adam，初始 1e-4；验证平台期倍率 0.5、耐心值 2、最低 1e-6 | 范数 1.0 |

两套配置均使用 batch size 128、训练种子 0、验证种子 4002026。检查点按完整验证集 MSE 选择；训练器只读取训练和验证文件。使用 float32，不启用混合精度。CPU 训练加上 `--device cpu`。

输出位于 `outputs_training/<配置名>/`：

- `best.pth`：按验证集选择的模型权重。
- `last.pt`：最后一个已完成轮次的模型、优化器、调度器和随机状态。
- `history.csv`：每轮训练/验证损失和学习率。
- `run.json`：配置、数据标识、源码哈希和环境信息。

使用相同配置和输出目录，从最近完成的轮次继续训练：

```bash
python scripts/train.py --config train_synthetic --resume
```

新一轮独立训练使用 `--output outputs_training/my_run`。如需在轮次边界暂停，添加 `--stop-after-epoch 1`；继续时去掉该选项并添加 `--resume`。论文冻结权重保留在 `checkpoints/`。评估自己训练的模型：

```bash
python scripts/evaluate.py --config main --checkpoint outputs_training/train_synthetic/best.pth --output outputs_retrained --device cuda
python scripts/summarize.py outputs_retrained/main
```

TRACON 模型使用 `--config tracon`，检查点路径改为 `outputs_training/train_tracon/best.pth`。续训时保持相同设备和软件环境；CUDA 独立训练即使种子相同，也可能产生微小数值差异。

## 参数与随机种子

| 文件 | 设置 |
|---|---|
| `configs/<实验名>.json` | 数据集、杂波强度、检测概率、实现种子和检查点 |
| `configs/tracker.json` | IMM-PDA 模型、波门、初始化和反馈系数 |
| `configs/model.json` | InforMTP 网络结构 |
| `ipa_ltp/streams.py` | 杂波、检测和候选排序的独立随机流 |

采样间隔为 6 s。预测器接收由 31 个位置构成的 30 个增量，预测未来 1–5 步（6–30 s）。复现论文时保持所提供的配置、冻结输入和种子。初始化、推理种子及指标定义见 [复现细节](docs/reproducibility.md)。

## 致谢与许可

本实现基于 [InforMTP](https://github.com/poem-flower/InforMTP) 和 [Informer](https://github.com/zhouhaoyi/Informer2020)。自有代码及文档采用 [MIT 许可](LICENSE)，上游网络许可见 [第三方声明](THIRD_PARTY_NOTICES.md)。TRACON 原始数据由用户按 NASA 上游条款获取。

## 复现协议细节

### 随机流

种子函数对紧凑 JSON `[root, *keys]` 计算 SHA-256，将前八字节按小端解释，再对 `2**63-1` 取模。NumPy 使用 `default_rng`（PCG64）。

- 常规实现根种子：20261022–20261026。
- 持续时间偏移与配对对照：202610251701–202610251705。
- 杂波键：`(root, 'clutter', dataset_stream, trajectory_id, intensity_level, scan)`。
- 检测键：`(root, 'detection', dataset_stream, trajectory_id, scan)`。
- 候选排序键：`(root, 'order', dataset_stream, trajectory_id, intensity_level, scan)`，使用稳定排序。
- 网络稀疏注意力：每次调用前执行 `torch.manual_seed(seed(20261021, 'inference', dataset_stream, trajectory_id, realization, scan))`。
- TRACON 使用原 6000 样本池中的 `source_index` 和流名 `TRACON_U400_TEST`；持续时间偏移与对照共用流名 `duration_paired`。

合成真值和目标源含噪量测由 `data/*.npz` 提供，同一轨迹五次实现共用目标量测噪声。原生成种子为 0；高机动目标量测残差从 1200 m 按 1/3 缩放至 400 m，并保留 float32 舍入。精确复现使用提供的冻结数组，重新抽取噪声可能产生差异。两种生成器共用运动生成函数，持续转弯包装器只启用持续时间干预及触发记录。

### 初始化与统计

扫描从 0 编号，0–30 为已知来源含噪初始化历史。在扫描 1 用前两次量测初始化，从扫描 2 递推；扫描 30 首次调用网络，扫描 31 首次反馈，此后只向跟踪器传入候选坐标。评价起点为 `31 .. frame_count-6`（含端点），时距为 0–5；合成轨迹 300 帧，TRACON 67 帧，采样间隔 6 s。

逐时距原始 RMSE 为 `sqrt(mean(error²))`，有界 RMSE 为 `sqrt(mean(min(error,5000)²))`。各轨迹先平均实现，再计算轨迹级均值与样本标准差（ddof=1）。持续超限为至少连续三帧当前位置误差大于 5000 m。P99 先在每次实现内合并轨迹与帧的当前位置误差求分位数，再平均实现。所有运行均纳入统计。

`--ids` 保留原始轨迹编号与种子；部分轨迹运行只统计所选范围。跨 CPU/CUDA 或软件版本的数值差异可能在闭环中累积。检查点由验证集选择，运行前校验哈希；`data/manifest.json` 提供合成输入校验值。
