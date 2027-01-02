<h1 align="center">PneumoniaMNIST classification lab</h1>

<p align="center">Compare an SVM and a CNN with threshold replay, probability calibration and external validation.</p>

<p align="center">
  <a href="https://github.com/xuyuanbao666/pneumoniamnist-svm-cnn/releases/tag/v1.0.0">Weights</a> &nbsp;·&nbsp; <a href="docs/reproduce.md">Protocol</a> &nbsp;·&nbsp; <a href="docs/data.md">Data notes</a> &nbsp;·&nbsp; <a href="upgrade/results_verified.csv">Metrics</a> &nbsp;·&nbsp; <a href="README.md">简体中文</a>
</p>

> [!IMPORTANT]
> Research and education only. Do not use these model scores for diagnosis or treatment. Do not share personal scans or identifiable information in this repository.

<p align="center">
  <a href="upgrade/results_verified.csv"><img src="docs/readme/errors.svg" width="100%" alt="On 621 internal test images, the baseline has 65 false positives and one false negative. The revised model has 31 false positives and 13 false negatives."></a>
</p>

The paired comparison below uses **seed 42** and the same 621 internal test images. The revised CNN reduced false positives from 65 to 31 and increased false negatives from 1 to 13. Training data, preprocessing and the decision rule changed together. The chart cannot isolate any one of those changes.

## Choose how to reproduce the experiment

| Goal | Requirements | Entry point |
| --- | --- | --- |
| Replay 621 saved predictions | Python and NumPy | `python demo.py --replay` |
| Recompute the reported metrics | Saved scores, no GPU | `python verify_study.py` |
| Run inference and Grad-CAM | Model packages, verified weights and data | [Live setup](docs/english.md) |
| Train the full grid | Six training fractions, three seeds and two models, then six follow-up runs | [Protocol](docs/reproduce.md) |

## Run the replay

Use Python 3.11–3.13 in an isolated environment. Run these commands from the repository root.

```sh
python -m pip install "numpy>=2,<3"
python -m unittest discover -s tests -v
python verify_study.py
python demo.py --replay
```

The local page uses Chinese labels. Choose **83 / 88 对照** and move the baseline CNN threshold from 0.50 to 0.79. One false positive clears while another case becomes a false negative. Replay uses saved scores and does not read images or run inference.

<p align="center">
  <a href="docs/english.md"><img src="docs/score-replay.png" width="90%" alt="Local replay with two model thresholds and a confusion matrix."></a>
</p>

## Read the external result separately

On the NIH ChestMNIST subset, the revised CNN reached a mean ROC-AUC of approximately 0.6475 across three seeds. Labels come from reports. All-zero fields do not prove normality. The Shenzhen holdout contains only negatives, so it cannot estimate sensitivity. A calibration fitted on the NIH validation split is specific to that source.

[Verified metrics](upgrade/results_verified.csv) · [Data sources](docs/data.md) · [Model definitions](models.py) · [Evaluation](evaluate.py) · [Code license](LICENSE)

The code uses the MIT license. Dataset terms remain separate.
