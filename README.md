<h1 align="center">胸片分类实验室 · PneumoniaMNIST</h1>

<p align="center">同一批测试图，误报减少了，漏报会怎样变化？对比 RFF-SVM 和 ResSE-CNN，回放阈值并检查外部表现。</p>

<p align="center">
  <a href="https://github.com/xuyuanbao666/pneumoniamnist-svm-cnn/releases/tag/v1.0.0">模型权重</a> &nbsp;·&nbsp; <a href="docs/reproduce.md">复现指南</a> &nbsp;·&nbsp; <a href="docs/data.md">数据说明</a> &nbsp;·&nbsp; <a href="upgrade/results_verified.csv">指标表</a> &nbsp;·&nbsp; <a href="README.en.md">English</a>
</p>

> **仅供机器学习教学和研究。** 模型分数不能解释为个人患病概率，Grad-CAM 不能确认病灶。请勿将本项目用于医疗决策，也请勿在 Issue、提交或截图中附带个人影像和身份信息。

<p align="center">
  <a href="upgrade/results_verified.csv"><img src="docs/readme/errors.svg" width="100%" alt="种子 42 下的内部测试对比。原版 CNN 误报 65、漏报 1，新版误报 31、漏报 13。"></a>
</p>

固定种子 42，在同一批 **621 张内部测试图** 上，原版 CNN 的误报为 65 张、漏报为 1 张。新版的误报降到 31 张，漏报增至 13 张。训练样本、图像预处理和决策规则都有调整，不能把差异全部归因于阈值。可查看 [逐项指标](upgrade/results_verified.csv)。

## 选择复现路径

| 目标 | 准备 | 入口 |
| --- | --- | --- |
| 操作阈值，查看混淆矩阵 | Python 和 NumPy | `python demo.py --replay` |
| 从已有分数核算结果 | 无需 GPU 或原始影像 | `python verify_study.py` |
| 运行模型和观察 Grad-CAM | 安装依赖、准备权重和对应数据 | [推理资源准备脚本](setup_demo.py) |
| 复现 36 组主实验与 6 组补充训练 | 核对数据来源、划分和随机种子 | [复现指南](docs/reproduce.md) |

<p align="center">
  <a href="docs/reproduce.md"><img src="docs/score-replay.png" width="90%" alt="本机得分回放。调整两种分类器的阈值，观察混淆矩阵。"></a>
</p>

## 快速启动

建议使用 Python 3.11–3.13，在独立虚拟环境中运行。以下命令适用于 Windows、macOS 和 Linux。

```bash
git clone https://github.com/xuyuanbao666/pneumoniamnist-svm-cnn.git
cd pneumoniamnist-svm-cnn
python -m pip install "numpy>=2,<3"
python demo.py --replay
```

**得分回放**只需 NumPy，使用仓库内保存的数值记录。程序会打开浏览器，服务仅监听 `127.0.0.1`。回放不加载影像、生成热图或接受外部上传。

1. 选择 **28 号**，查看两种分类器对同一张图的判断。
2. 选择 **83 / 88 对照**，将原版 CNN 阈值从 0.50 调到 0.79。正常的 83 号由误报变为正确，肺炎标签的 88 号由正确变为漏报。
3. 切回单张视图，比较两条路线的特异度和灵敏度。用右上角的“结束演示”关闭服务。

### 本机推理与 Grad-CAM

```bash
python -m pip install -r requirements.txt
python setup_demo.py
python demo.py --live
```

准备脚本下载并校验四份种子 42 权重，从公开基准在本机生成图像缓存和外观参考库，无需重新训练。CPU 即可运行。默认尝试从 Zenodo 获取原始 64 像素文件。若网络不可达，可使用 `python setup_demo.py --skip-64`。这种情况下新版模型仍可实时运行，原版测试编号和双图对照使用保存的分数，界面有标识。需要完整的旧版推理时见[离线准备与数据说明](docs/reproduce.md#本地已有文件)。

Windows 安装依赖后也可以双击 `start.cmd`。没有准备好推理资源时会进入回放模式。导入本地图片时默认隐藏分数，不直接判类。上传内容仅在本机内存处理。

## 实验结果

### 样本量改变时，哪一条路线更准？

原实验使用同一训练子集、验证集和测试集，按 6 档训练规模 × 3 个随机种子 × 2 种模型运行。下表为原模型阈值 0.50 下的三次平均准确率。

| 训练图 | 234 | 469 | 1,172 | 2,345 | 3,518 | 4,690 |
|---|---:|---:|---:|---:|---:|---:|
| RFF-SVM | **81.48%** | 83.95% | 85.56% | 86.37% | 87.60% | 87.55% |
| ResSE-CNN | 62.32% | **87.06%** | **88.03%** | **89.64%** | **90.34%** | **91.30%** |

234 张这一档，CNN 的预测分数全部高于 0.50，准确率恰好等于肺炎图占比。各档都训练 25 轮，样本数和更新次数同时变化。469 张只是已测档位，不能视为通用分界。

### 误报降低，漏报如何变化？

下表固定种子 42，使用同一批 **234 张正常图、387 张肺炎图**。原方案阈值为 0.50，补充方案按各自的验证集规则选择阈值。

| 模型 | 阈值 | 误报 | 漏报 | 特异度 | 灵敏度 | 准确率 |
|---|---:|---:|---:|---:|---:|---:|
| 原 RFF-SVM | 0.500 | 71 | 10 | 69.66% | 97.42% | 86.96% |
| 新 RFF-SVM | 0.839 | 37 | 21 | 84.19% | 94.57% | 90.66% |
| 原 ResSE-CNN | 0.500 | 65 | 1 | 72.22% | 99.74% | 89.37% |
| 新 ResSE-CNN | 0.786 | 31 | 13 | 86.75% | 96.64% | 92.91% |

三种种子下，CNN 平均误报由 46.33 张降至 31.67 张，平均漏报由 7.67 张增至 13.67 张。新版同时调整训练样本、输入处理和决策规则，无法把全部变化归因于某一个组件。两种模型独立预测，所有图均参与统计。

### 换到其他来源会怎样？

| 评估 | 观察到的结果 | 解释范围 |
| --- | --- | --- |
| 深圳正常片 | 前 20 张用于训练，另有 44 张用于同源留出检查。种子 42 下 CNN 误报由 25 张降至 1 张 | 这 44 张均为阴性，无法用来估计灵敏度 |
| NIH ChestMNIST | 从测试分区筛出 12,170 张，其中 242 张有肺炎标记，其余 11,928 张的 14 项标记均为零。新版 CNN 三次平均 ROC-AUC 约 0.6475，平均灵敏度约 45.87% | 标签来自报告，全零记录不能证明影像经医生确认正常 |

**校准能直接迁移吗？** 种子 42 的 CNN 在 NIH 子集上，Brier 分数由映射前的 0.1557 升到使用儿童数据映射后的 0.3016。事后使用独立的 NIH 验证分区重新拟合，分数降至 0.0194。采用等效阈值时分类结果不变。该映射仅用于这个来源的分析，未应用于来源未知的图片。

[原始 108 条指标](results/metrics.csv) · [逐种子汇总](results/summary.json) · [跨来源评估表](upgrade/results_verified.csv) · [本地重新校准](upgrade/local_NIH.json)

## 复核结果

运行以下两条命令即可从逐图得分重新计算指标，不需要 GPU、权重或原始影像。

```bash
python -m unittest discover -s tests -v
python verify_study.py
```

| 入口 | 用途 |
|---|---|
| [models.py](models.py) | HOG、LBP、随机傅里叶映射、残差块、SE 与 Grad-CAM |
| [train.py](train.py) 和 [summarize.py](summarize.py) | 原 36 组训练、阈值选择和配对检验 |
| [fit_upgrade.py](fit_upgrade.py) 和 [evaluate.py](evaluate.py) | 补充训练、验证集三分、阈值选择与内外部评估 |
| [holdout.py](holdout.py) 和 [localcal.py](localcal.py) | 深圳留出检查、NIH 重新校准 |
| [demo.py](demo.py) 和 [index.html](index.html) | 本机推理和交互回放 |

## 许可与引用

代码按 [MIT](LICENSE) 开源。第三方数据保留各自的许可和署名要求，见[数据出处、版本和限制](docs/data.md)。仓库不包含胸片像素文件、个人上传图片或课程提交材料。
