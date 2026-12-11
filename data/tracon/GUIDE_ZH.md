# TRACON 数据准备

[English](README.md) | [中文](GUIDE_ZH.md)

## 下载源数据

使用 NASA Northern California TRACON 2006 年 1–3 月数据：

- https://data.nasa.gov/dataset/flight-tracks-northern-california-tracon
- https://c3.ndc.nasa.gov/dashlink/resources/132/

下载 [downloads.json](downloads.json) 中列出的五个 ZIP 文件，保留文件名并放入同一目录。预处理脚本会核对 SHA-256。原始数据按上游条款获取和使用。

## 准备测试集

在仓库根目录运行：

```bash
python data/prepare_tracon.py --raw-dir /path/to/archives
```

脚本生成包含全部 600 条测试片段的 `data/TRACON.npz`。[划分清单](selection.csv) 保存原始记录标识、源数据哈希、窗口位置和固定的训练/验证/测试划分（4200/1200/600）。

脚本按原质量规则为每条记录重建一个 396 s 窗口，先以 PCHIP 构造 4 s 间隔的位置，将 XY 平移 +80000 m 至实验坐标，再线性重采样为 67 个 6 s 间隔的位置。各坐标添加标准差为 400 m 的独立高斯噪声。每条记录的种子取 SHA-256(`TRACON-U400-v1|record_id`) 前八个字节，按大端整数解释。先以 float64 构造，再分别将参考位置和含噪位置转成 float32。

重建其他固定划分：

```bash
python data/prepare_tracon.py --raw-dir /path/to/archives --split validation
python data/prepare_tracon.py --raw-dir /path/to/archives --split train
```

上述命令分别生成 `data/TRACON_validation.npz` 和 `data/TRACON_train.npz`，随后可运行 `python scripts/train.py --config train_tracon` 训练领域模型。

## 运行 IPA-LTP

```bash
python scripts/evaluate.py --config tracon --device cuda
python scripts/summarize.py outputs/tracon
```

配置自动加载在 TRACON 训练集上独立训练的 `checkpoints/tracon.pth`。使用 CPU 时改为 `--device cpu`。区域 Poisson 杂波在评估时生成；实验采用实录参考航迹及合成量测噪声和杂波。
