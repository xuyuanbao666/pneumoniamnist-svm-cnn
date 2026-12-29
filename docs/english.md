# PneumoniaMNIST classification and calibration

This is a teaching project comparing a random Fourier feature SVM with a residual CNN using squeeze-and-excitation blocks. It includes a local browser interface, training scripts, frozen evaluation records, and a separate cross-source calibration study. **For research and education only. Do not use for diagnosis or treatment.**

## Explore the saved predictions

With Python 3.11–3.13, run the following commands from the repository root. No radiographs, weights or GPU are needed for replay.

```bash
python -m pip install "numpy>=2,<3"
python -m unittest discover -s tests -v
python verify_study.py
python demo.py --replay
```

The local interface is in Chinese. Click **83 / 88 对照** and change the baseline CNN threshold from 0.50 to 0.79. The normal example stops triggering a false positive, while the positive example becomes a false negative. The matrix and counts use 621 deduplicated pediatric test images. Replay does not run inference.

## Live CPU inference

```bash
python -m pip install -r requirements.txt
python setup_demo.py
python demo.py --live
```

The setup script verifies four [seed-42 checkpoints](https://github.com/xuyuanbao666/pneumoniamnist-svm-cnn/releases/tag/v1.0.0) and builds the high-resolution cache from public Parquet files. If the original 64 px file cannot be downloaded from Zenodo, use `--skip-64`; in this mode the updated models still run locally, but the baseline benchmark examples use stored scores. To supply an existing file, use `--original /path/to/pneumoniamnist_64.npz`. The web server listens only on loopback. Do not share private images or clinical information.

## Reading the numbers

The original study used six training fractions and three seeds for each model (36 configurations). The follow-up used three seeds for each of the two models (6 configurations). Only the training sets were enlarged; the updated CNN also used 128 px images. With seed 42 the updated CNN reduced false positives from 65 to 31, while false negatives increased from 1 to 13. This comparison changes multiple conditions, including the threshold.

On a separate NIH ChestMNIST subset with report-derived labels, the updated CNN had a mean ROC-AUC of 0.6475 over three seeds. The control group has no positive marks in the 14 fields, which does not establish normality. See [results](../upgrade/results_verified.csv), [data attribution](data.md), [reproduction](reproduce.md) and the [MIT license for code](../LICENSE).
