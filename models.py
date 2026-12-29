import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset

# =====================================================================
# Global Configuration & Reproducibility
# =====================================================================
SEED = 42
RESIDUAL = USE_SE = AUG = True


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "pneumoniamnist_64.npz")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# =====================================================================
# 1. Dataset Loader (PneumoniaMNIST-64, MedMNIST v2)
# =====================================================================
def load_pneumoniamnist():
    d = np.load(DATA_PATH)
    x_train = d["train_images"].astype(np.float32) / 255.0
    y_train = d["train_labels"].reshape(-1).astype(np.int64)
    x_val = d["val_images"].astype(np.float32) / 255.0
    y_val = d["val_labels"].reshape(-1).astype(np.int64)
    x_test = d["test_images"].astype(np.float32) / 255.0
    y_test = d["test_labels"].reshape(-1).astype(np.int64)
    return x_train, y_train, x_val, y_val, x_test, y_test


# =====================================================================
# 2. Handcrafted Medical Image Features for Traditional ML (RBF-SVM)
#    HOG (1764) + LBP (256) + Spatial Intensity Stats (80) = 2100 dims
# =====================================================================
def extract_hog_batch(images, n_bins=9, cell_size=8):
    """Vectorized HOG for (N, 64, 64) images -> (N, 1764)."""
    N, H, W = images.shape
    gx = np.zeros_like(images)
    gy = np.zeros_like(images)
    gx[:, :, 1:-1] = images[:, :, 2:] - images[:, :, :-2]
    gy[:, 1:-1, :] = images[:, 2:, :] - images[:, :-2, :]
    mag = np.sqrt(gx**2 + gy**2)
    ang = (np.arctan2(gy, gx) * 180.0 / np.pi) % 180.0

    bin_width = 180.0 / n_bins
    bin_f = ang / bin_width
    b0 = np.floor(bin_f).astype(np.int32) % n_bins
    b1 = (b0 + 1) % n_bins
    w1 = bin_f - np.floor(bin_f)
    w0 = 1.0 - w1

    n_cy = H // cell_size
    n_cx = W // cell_size
    hist = np.zeros((N, n_cy, n_cx, n_bins), dtype=np.float32)

    mag_c = (
        mag.reshape(N, n_cy, cell_size, n_cx, cell_size)
        .transpose(0, 1, 3, 2, 4)
        .reshape(N, n_cy, n_cx, -1)
    )
    b0_c = (
        b0.reshape(N, n_cy, cell_size, n_cx, cell_size)
        .transpose(0, 1, 3, 2, 4)
        .reshape(N, n_cy, n_cx, -1)
    )
    b1_c = (
        b1.reshape(N, n_cy, cell_size, n_cx, cell_size)
        .transpose(0, 1, 3, 2, 4)
        .reshape(N, n_cy, n_cx, -1)
    )
    w0_c = (
        w0.reshape(N, n_cy, cell_size, n_cx, cell_size)
        .transpose(0, 1, 3, 2, 4)
        .reshape(N, n_cy, n_cx, -1)
    )
    w1_c = (
        w1.reshape(N, n_cy, cell_size, n_cx, cell_size)
        .transpose(0, 1, 3, 2, 4)
        .reshape(N, n_cy, n_cx, -1)
    )

    for b in range(n_bins):
        hist[:, :, :, b] = np.sum(np.where(b0_c == b, mag_c * w0_c, 0.0), axis=-1) + np.sum(
            np.where(b1_c == b, mag_c * w1_c, 0.0), axis=-1
        )

    blocks = []
    eps = 1e-5
    for r in range(n_cy - 1):
        for c in range(n_cx - 1):
            blk = hist[:, r : r + 2, c : c + 2, :].reshape(N, -1)
            norm = np.sqrt(np.sum(blk**2, axis=1, keepdims=True) + eps**2)
            blk = np.clip(blk / norm, 0.0, 0.2)
            norm2 = np.sqrt(np.sum(blk**2, axis=1, keepdims=True) + eps**2)
            blocks.append(blk / norm2)
    return np.concatenate(blocks, axis=1).astype(np.float32)


def extract_lbp_batch(images, n_grid=4, n_bins=16):
    """Vectorized 8-neighbor LBP histograms over 4x4 spatial blocks -> (N, 256)."""
    N, H, W = images.shape
    pad = np.pad(images, ((0, 0), (1, 1), (1, 1)), mode="edge")
    center = pad[:, 1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros((N, H, W), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        nb = pad[:, 1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
        code |= (nb >= center).astype(np.uint8) << bit

    q = (code >> 4).astype(np.int32)
    bs = H // n_grid
    q_blk = (
        q.reshape(N, n_grid, bs, n_grid, bs)
        .transpose(0, 1, 3, 2, 4)
        .reshape(N, n_grid * n_grid, bs * bs)
    )
    feats = np.zeros((N, n_grid * n_grid, n_bins), dtype=np.float32)
    for b in range(n_bins):
        feats[:, :, b] = np.mean(q_blk == b, axis=-1)
    return feats.reshape(N, -1)


def extract_spatial_stats(images, n_grid=4):
    """Mean, std, 25th, 50th, 75th percentiles over 4x4 spatial grid -> (N, 80)."""
    N, H, W = images.shape
    bs = H // n_grid
    blk = (
        images.reshape(N, n_grid, bs, n_grid, bs)
        .transpose(0, 1, 3, 2, 4)
        .reshape(N, n_grid * n_grid, bs * bs)
    )
    mean = np.mean(blk, axis=-1)
    std = np.std(blk, axis=-1)
    q25 = np.percentile(blk, 25, axis=-1)
    q50 = np.percentile(blk, 50, axis=-1)
    q75 = np.percentile(blk, 75, axis=-1)
    return np.concatenate([mean, std, q25, q50, q75], axis=1).astype(np.float32)


def extract_medical_features(images):
    hog = extract_hog_batch(images)
    lbp = extract_lbp_batch(images)
    stats = extract_spatial_stats(images)
    return np.concatenate([hog, lbp, stats], axis=1).astype(np.float32)


# =====================================================================
# 3. Evaluation Metrics & Threshold Analysis
# =====================================================================
def compute_roc_pr(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    P = int(np.sum(y_true == 1))
    N = int(np.sum(y_true == 0))
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)

    distinct = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tps_d = tps[distinct]
    fps_d = fps[distinct]
    thresh_d = s_sorted[distinct]

    fpr = np.r_[0.0, fps_d / max(N, 1)]
    tpr = np.r_[0.0, tps_d / max(P, 1)]
    thresholds = np.r_[s_sorted[0] + 1e-6, thresh_d]
    auc_roc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))

    precision = tps_d / np.maximum(tps_d + fps_d, 1)
    recall = tps_d / max(P, 1)
    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]
    average_precision = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))
    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "auc_roc": auc_roc,
        "precision": precision,
        "recall": recall,
        "average_precision": average_precision,
    }


def compute_binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    acc = (tp + tn) / len(y_true)
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (sens + spec)
    prec_p = tp / max(tp + fp, 1)
    f1_p = 2 * prec_p * sens / max(prec_p + sens, 1e-12)
    prec_n = tn / max(tn + fn, 1)
    f1_n = 2 * prec_n * spec / max(prec_n + spec, 1e-12)
    macro_f1 = 0.5 * (f1_p + f1_n)

    roc_pr = compute_roc_pr(y_true, y_prob)
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision_pneumonia": float(prec_p),
        "f1_pneumonia": float(f1_p),
        "precision_normal": float(prec_n),
        "f1_normal": float(f1_n),
        "macro_f1": float(macro_f1),
        "auc_roc": roc_pr["auc_roc"],
        "average_precision": roc_pr["average_precision"],
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "y_pred": y_pred,
        "roc_pr": roc_pr,
    }


def threshold_sweep(y_true, y_prob):
    taus = np.linspace(0.05, 0.95, 91)
    sens_list, spec_list, acc_list, f1_list, j_list = [], [], [], [], []
    for t in taus:
        yp = (y_prob >= t).astype(np.int64)
        tn = int(np.sum((y_true == 0) & (yp == 0)))
        fp = int(np.sum((y_true == 0) & (yp == 1)))
        fn = int(np.sum((y_true == 1) & (yp == 0)))
        tp = int(np.sum((y_true == 1) & (yp == 1)))
        se = tp / max(tp + fn, 1)
        sp = tn / max(tn + fp, 1)
        ac = (tp + tn) / len(y_true)
        pr = tp / max(tp + fp, 1)
        f1 = 2 * pr * se / max(pr + se, 1e-12)
        sens_list.append(float(se))
        spec_list.append(float(sp))
        acc_list.append(float(ac))
        f1_list.append(float(f1))
        j_list.append(float(se + sp - 1.0))

    youden_idx = int(np.argmax(j_list))
    high_sens_candidates = [i for i, se in enumerate(sens_list) if se >= 0.95]
    hs_idx = (
        max(high_sens_candidates, key=lambda i: spec_list[i])
        if high_sens_candidates
        else int(np.argmax(sens_list))
    )

    return {
        "taus": taus,
        "sens": np.array(sens_list),
        "spec": np.array(spec_list),
        "acc": np.array(acc_list),
        "f1": np.array(f1_list),
        "youden_tau": float(taus[youden_idx]),
        "youden_sens": sens_list[youden_idx],
        "youden_spec": spec_list[youden_idx],
        "youden_acc": acc_list[youden_idx],
        "youden_f1": f1_list[youden_idx],
        "youden_bal_acc": 0.5 * (sens_list[youden_idx] + spec_list[youden_idx]),
        "high_sens_tau": float(taus[hs_idx]),
        "high_sens_sens": sens_list[hs_idx],
        "high_sens_spec": spec_list[hs_idx],
        "high_sens_acc": acc_list[hs_idx],
        "high_sens_f1": f1_list[hs_idx],
    }


# =====================================================================
# 4. Traditional ML Model: Class-Weighted RFF RBF-SVM (HOG+LBP+Stats)
# =====================================================================
class WeightedRFFSVM(nn.Module):
    """Explicit RBF Kernel SVM via Random Fourier Features (Rahimi & Recht, 2007)."""

    def __init__(self, in_features, rff_dim=2048, gamma=0.001):
        super().__init__()
        gen = torch.Generator().manual_seed(SEED)
        W = torch.randn(in_features, rff_dim, generator=gen) * np.sqrt(2.0 * gamma)
        b = torch.rand(rff_dim, generator=gen) * (2.0 * np.pi)
        self.register_buffer("W", W)
        self.register_buffer("b", b)
        self.scale = float(np.sqrt(2.0 / rff_dim))
        self.fc = nn.Linear(rff_dim, 2)

    def forward(self, x):
        z = self.scale * torch.cos(x @ self.W + self.b)
        return self.fc(z)


def weighted_squared_hinge_loss(scores, targets, class_weights):
    y_oh = F.one_hot(targets, num_classes=2).float() * 2.0 - 1.0
    hinge = torch.clamp(1.0 - y_oh * scores, min=0.0) ** 2
    sample_w = class_weights[targets].unsqueeze(1)
    return (hinge * sample_w).mean()


def fit_balanced_platt_scaling(val_margins, val_y, class_weights_vec):
    """
    Calibrate SVM margins (s1 - s0) -> probability strictly on D_val.
    Uses the same training-derived inverse-frequency weights so probability calibration
    remains consistent with the class-balanced training objective (zero test leakage).
    """
    m_t = torch.tensor(val_margins, dtype=torch.float32)
    y_t = torch.tensor(val_y, dtype=torch.float32)
    w_t = torch.tensor([class_weights_vec[int(yy)] for yy in val_y], dtype=torch.float32)

    a = nn.Parameter(torch.tensor(1.0))
    b = nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=60)

    def closure():
        opt.zero_grad()
        logits = a * m_t + b
        per_sample = F.binary_cross_entropy_with_logits(logits, y_t, reduction="none")
        loss = (per_sample * w_t).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(a.detach().item()), float(b.detach().item())


def train_rbf_svm(
    x_tr,
    y_tr,
    x_va,
    y_va,
    class_weights_vec,
    gamma=0.0005,
    rff_dim=2048,
    epochs=25,
    batch_size=256,
    lr=3e-3,
    wd=1e-3,
    device=torch.device("cpu"),
):
    set_seed(SEED)
    model = WeightedRFFSVM(in_features=x_tr.shape[1], rff_dim=rff_dim, gamma=gamma).to(device)
    cw = torch.tensor(class_weights_vec, dtype=torch.float32, device=device)

    tr_ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr))
    tx, ty = (a.to(device) for a in tr_ds.tensors)
    rng = torch.Generator().manual_seed(SEED)
    va_x_t = torch.from_numpy(x_va).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    with torch.no_grad():
        tx = model.scale * torch.cos(tx @ model.W + model.b)
        vz = model.scale * torch.cos(va_x_t @ model.W + model.b)
    history = {"train_loss": [], "val_auc": []}
    best_auc = -1.0
    best_state = None
    best_epoch = 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        total_n = 0
        for ids in torch.randperm(len(tx), generator=rng).to(device).split(batch_size):
            bx, by = tx[ids], ty[ids]
            opt.zero_grad()
            scores = model.fc(bx)
            loss = weighted_squared_hinge_loss(scores, by, cw)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(by)
            total_n += len(by)
        sched.step()

        model.eval()
        with torch.no_grad():
            vs = model.fc(vz).cpu().numpy()
            vm = vs[:, 1] - vs[:, 0]
            auc = compute_roc_pr(y_va, vm)["auc_roc"]

        history["train_loss"].append(total_loss / total_n)
        history["val_auc"].append(auc)

        if auc > best_auc:
            best_auc = auc
            best_epoch = ep + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.to(device).eval()

    with torch.no_grad():
        vs = model.fc(vz).cpu().numpy()
        vm = vs[:, 1] - vs[:, 0]
    a, b = fit_balanced_platt_scaling(vm, y_va, class_weights_vec)
    return model, a, b, history, train_time, best_auc, best_epoch


def eval_rbf_svm(model, a, b, x, device=torch.device("cpu")):
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        xt = torch.from_numpy(x).to(device)
        scores = model(xt).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_time = time.perf_counter() - t0
    margins = scores[:, 1] - scores[:, 0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(a * margins + b, -40.0, 40.0)))
    return probs, infer_time


# =====================================================================
# 5. Deep Learning Model: Improved ResSE-CNN
# =====================================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        w = x.mean(dim=(2, 3))
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w)).view(b, c, 1, 1)
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c) if USE_SE else nn.Identity()
        self.skip = RESIDUAL
        if not self.skip:
            self.shortcut = nn.Identity()
        elif stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + self.shortcut(x) if self.skip else out, inplace=True)


class ResSECNN(nn.Module):
    """Lightweight Residual Squeeze-and-Excitation CNN with Global Average Pooling (179,324 params)."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResSEBlock(24, 24, stride=1)  # 64x64
        self.layer2 = ResSEBlock(24, 48, stride=2)  # 32x32
        self.layer3 = ResSEBlock(48, 96, stride=2)  # 16x16
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(96, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x.mean(dim=(2, 3))  # Global Average Pooling
        x = self.drop(x)
        return self.fc(x)


def augment_xray_batch(bx):
    """Online anatomy-preserving medical CXR augmentation on GPU tensor (B, 1, 64, 64)."""
    B = bx.size(0)
    flip_mask = torch.rand(B, device=bx.device) < 0.5
    if flip_mask.any():
        bx[flip_mask] = torch.flip(bx[flip_mask], dims=[3])

    dx = (torch.rand(B, device=bx.device) * 2 - 1) * (4.0 / 32.0)
    dy = (torch.rand(B, device=bx.device) * 2 - 1) * (4.0 / 32.0)
    theta = torch.zeros((B, 2, 3), device=bx.device, dtype=bx.dtype)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = dx
    theta[:, 1, 2] = dy
    grid = F.affine_grid(theta, bx.size(), align_corners=False)
    bx = F.grid_sample(bx, grid, mode="bilinear", padding_mode="border", align_corners=False)

    scale = 1.0 + (torch.rand(B, 1, 1, 1, device=bx.device) * 2 - 1) * 0.12
    shift = (torch.rand(B, 1, 1, 1, device=bx.device) * 2 - 1) * 0.08
    bx = bx * scale + shift
    bx = bx + torch.randn_like(bx) * 0.02
    return torch.clamp(bx, 0.0, 1.0)


def train_resse_cnn(
    x_tr,
    y_tr,
    x_va,
    y_va,
    class_weights_vec,
    epochs=25,
    batch_size=128,
    lr=1e-3,
    wd=1e-4,
    device=torch.device("cpu"),
):
    set_seed(SEED)
    model = ResSECNN(num_classes=2).to(device, memory_format=torch.channels_last)
    tr_ds = TensorDataset(torch.from_numpy(x_tr[:, None, :, :]), torch.from_numpy(y_tr))
    tx, ty = (a.to(device) for a in tr_ds.tensors)
    rng = torch.Generator().manual_seed(SEED)
    va_x_t = torch.from_numpy(x_va[:, None, :, :]).to(device)

    cw_t = torch.tensor(class_weights_vec, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cw_t)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = {"train_loss": [], "val_auc": [], "val_bal_acc": []}
    best_auc = -1.0
    best_state = None
    best_epoch = 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        total_n = 0
        for ids in torch.randperm(len(tx), generator=rng).to(device).split(batch_size):
            bx, by = tx[ids], ty[ids]
            if AUG:
                bx = augment_xray_batch(bx)
            opt.zero_grad()
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                logits = model(bx)
                loss = criterion(logits, by)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(by)
            total_n += len(by)
        sched.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(va_x_t)
            v_probs = F.softmax(v_logits, dim=1)[:, 1].cpu().numpy()
        vm = compute_binary_metrics(y_va, v_probs, threshold=0.5)
        history["train_loss"].append(total_loss / total_n)
        history["val_auc"].append(vm["auc_roc"])
        history["val_bal_acc"].append(vm["balanced_accuracy"])

        if vm["auc_roc"] > best_auc:
            best_auc = vm["auc_roc"]
            best_epoch = ep + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (ep + 1) % 5 == 0 or ep == 0 or ep == epochs - 1:
            print(
                f"  Epoch {ep + 1:02d}/{epochs} | tr_loss={total_loss / total_n:.4f} | "
                f"val_AUC={vm['auc_roc']:.4f} | val_Sens={vm['sensitivity'] * 100:.2f}% | val_Spec={vm['specificity'] * 100:.2f}%"
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.to(device).eval()
    return model, history, train_time, best_auc, best_epoch


def eval_resse_cnn(model, x, device=torch.device("cpu"), batch_size=256):
    model.eval()
    probs = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            bx = torch.from_numpy(x[i : i + batch_size, None, :, :]).to(device)
            logits = model(bx)
            p = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.append(p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_time = time.perf_counter() - t0
    return np.concatenate(probs), infer_time


# =====================================================================
# 6. Grad-CAM Spatial Attribution for ResSE-CNN
# =====================================================================
def compute_gradcam(model, img_2d, device):
    model.eval()
    acts, grads = [], []

    def fwd_hook(m, inp, out):
        acts.append(out)

    def bwd_hook(m, gin, gout):
        grads.append(gout[0])

    h1 = model.layer3.register_forward_hook(fwd_hook)
    h2 = model.layer3.register_full_backward_hook(bwd_hook)

    x_t = torch.from_numpy(img_2d[None, None, :, :]).to(device)
    x_t.requires_grad_(True)
    logits = model(x_t)
    prob = float(F.softmax(logits, dim=1)[0, 1].item())
    score = logits[0, 1]
    model.zero_grad()
    score.backward()

    h1.remove()
    h2.remove()

    A = acts[0][0]
    G = grads[0][0]
    weights = G.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * A).sum(dim=0, keepdim=True).unsqueeze(0))
    cam_up = (
        F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
        .detach()
        .cpu()
        .numpy()
    )
    if cam_up.max() > cam_up.min():
        cam_up = (cam_up - cam_up.min()) / (cam_up.max() - cam_up.min())
    else:
        cam_up = np.zeros((64, 64), dtype=np.float32)
    return cam_up.astype(np.float32), prob
