# 从保存的得分到完整重训

## 1. 用最少依赖检查结果

在仓库根目录运行。以下步骤只用 NumPy，不下载图片，不读取模型文件。

```bash
python -m pip install "numpy>=2,<3"
python -m unittest discover -s tests -v
python verify_study.py
python demo.py --replay
```

- 单元测试覆盖 36 个原始组合的 108 行指标、各档训练下标、原版的三个 CNN 阈值、两个新版模型的默认计数、深圳正常片留出计数与下载校验。
- `verify_study.py` 按保存的逐图分数复算 16 行主要评估与两项 NIH 重新校准。脚本使用断言，运行时请保留 Python 默认检查，不要传 `-O`。
- 每次打开回放都从归档加载分数，在浏览器内重算混淆矩阵。原编号 311、401、538 分别对应重复的 170、302、440，重复项不会再次计分。

## 2. 本机运行模型

```bash
python -m pip install -r requirements.txt
python setup_demo.py
python demo.py --live --no-browser
```

复制终端显示的本机地址。如果希望自动打开浏览器，去掉 `--no-browser`。端口默认动态分配，可另加 `--port 19087`。Windows 的 `start.cmd` 优先使用项目下 `.venv` 的解释器，其次使用系统 Python。

准备脚本获取 [v1.0.0 的四个模型文件](https://github.com/xuyuanbao666/pneumoniamnist-svm-cnn/releases/tag/v1.0.0)、PneumoniaMNIST 的三个 224 像素 Parquet 文件和可选的原始 64 像素 NPZ。合计约 181 MB，另需安装依赖和存放处理缓存。脚本检查每份文件的 SHA-256，按原顺序缩放到 128 像素，并检查转换后的像素摘要。未通过时请核对来源文件和 Pillow 版本。本次测试采用 Python 3.13.7、NumPy 2.3.3、Pillow 11.3.0、DuckDB 2.0.1 和 CPU 版 PyTorch 2.14.0。

| 文件 | 作用 |
|---|---|
| `results/SVM.pt`、`results/Full.pt` | 原 64 像素实验，种子 42 |
| `upgrade/42_SVM.pt`、`upgrade/42_CNN.pt` | 补充训练，种子 42 |
| `upgrade/42_fit.json` | 校准系数和决策阈值 |
| `upgrade/images128.npz`、`upgrade/review.npz` | 本地生成的高分辨率数组及外观参考库，不在 Git 中 |

原始 64 像素文件只有原版测试图推理、原 36 组训练和部分复现脚本需要。如果 Zenodo 不可用，可以用 `--skip-64` 跳过它。新版推理仍使用真实 128 像素输入。内置样本的原版分数和 83 / 88 双图对照将从归档回放。回放模式不显示该类别的 Grad-CAM。新上传的无标签图只在实时模式处理，始终先提示复核。

## 本地已有文件

如果已手动下载权重，把四份文件放入同一个目录。可以从下面的参数中任选需要的部分，预先填充本地缓存。缓存文件名和校验值见 [sources.json](../sources.json)，权重摘要见 [weights.sha256](weights.sha256)。

```bash
python setup_demo.py --weights-dir ./downloads --cache ./data/public --original ./downloads/pneumoniamnist_64.npz
```

仅取权重可用 `python setup_demo.py --weights-only`。已存在且校验失败的文件不会自动覆盖。GUI 的历史计数依赖归档权重与对应分数，不要在原目录混用重训检查点。

## 3. 重训与独立验证

原记录使用 RTX 4060 Laptop GPU、PyTorch 2.11.0+cu128、NumPy 2.5.5。硬件、版本、浮点精度和算子可能改变最后几位分数甚至最佳轮次。课堂演示只需要前两步。完整重训会写入结果目录，请在单独的克隆副本中执行。

**原 36 组**需先将校验匹配的 `pneumoniamnist_64.npz` 放入 `data/`。新建一个未使用的输出目录，避免加载同名历史文件。

```bash
python train.py --out rerun
python summarize.py --out rerun
python benchmark.py --out rerun
```

原脚本在同一输出目录遇到已经完成的配置会续跑。归档中的 `results/split.npz` 保存保留的原始下标，新协议使用相同划分，切勿将不同版本的数据下标混用。复查原特征和 Grad-CAM 可在完整准备后运行 `python visualize_features.py` 及 `python review_figures.py`。

**补充的 6 组**需准备原始 64 像素文件、原版种子 42 权重及原分组记录。下载下列研究文件前请阅读[数据说明](data.md)，确保有足够的空间。可将 `./data/public` 换成自己的独立缓存目录。

```bash
python fetch_study_data.py ./data/public
python prepare.py ./data/public internal normal external
python fit_upgrade.py 42 123 2026
python evaluate.py ./data/public base 42 123 2026
python holdout.py ./data/public
python localcal.py ./data/public
python verify_study.py --write
```

最后一条仅在重新计算新实验并明确要更新统计表时使用。每次变更数据、预处理方式、样本顺序或划分，都应重新建立独立缓存和结果目录，避免复用历史特征。 `base` 表示原方案种子 42，`42/123/2026` 表示补充训练的三个种子。

## 如何解释复核提示

外观距离采用 16 × 16 的分块均值，逐图标准化，与内部训练集最相似的 5 张参考图取平均欧氏距离再除以 16。阈值子集的第 95 百分位约为 0.564。输入过小、长宽比异常、灰度变化小、分类得分距阈值不超过 0.05 也会触发提示。提示不会改变指标。未提示仍可能分类错误，不能将这套规则当作可靠的临床异常检测方法。
