import os
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, classification_report

PROCESSED_PATH = "data/processed.pkl"
CHECKPOINT_PATH = "data/model.pt"
METRICS_PATH = "data/metrics.json"

BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3
HIDDEN = 128
LSTM_LAYERS = 2
DROPOUT = 0.25
PATIENCE = 10
DIR_W = 0.6
VOL_W = 0.4


class OptionsDataset(Dataset):
    def __init__(self, X, y_dir, y_vol):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_dir = torch.tensor(y_dir, dtype=torch.long)
        self.y_vol = torch.tensor(y_vol, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_dir[idx], self.y_vol[idx]


class LSTMAttnModel(nn.Module):
    def __init__(self, in_size, hidden, layers, dropout):
        super().__init__()
        self.input_proj = nn.Linear(in_size, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0, bidirectional=True)
        self.attn = nn.Linear(hidden * 2, 1)
        self.norm = nn.LayerNorm(hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.dir_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 2)
        )
        self.vol_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.last_attn = None

    def forward(self, x):
        x = self.input_proj(x)
        out, _ = self.lstm(x)
        out = self.norm(out)
        w = torch.softmax(self.attn(out).squeeze(-1), dim=1)
        self.last_attn = w.detach()
        ctx = (out * w.unsqueeze(-1)).sum(dim=1)
        ctx = self.drop(ctx)
        return self.dir_head(ctx), self.vol_head(ctx).squeeze(-1)


def softmax_np(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def run_epoch(model, loader, criterion_dir, criterion_vol, optimizer, device, training=True):
    model.train() if training else model.eval()
    tot_loss = correct = total = 0
    vp_list, vt_list = [], []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for Xb, yd, yv in loader:
            Xb, yd, yv = Xb.to(device), yd.to(device), yv.to(device)
            dl, vp = model(Xb)
            loss = DIR_W * criterion_dir(dl, yd) + VOL_W * criterion_vol(vp, yv)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            n = len(Xb)
            tot_loss += loss.item() * n
            correct += (dl.argmax(1) == yd).sum().item()
            total += n
            vp_list.extend(vp.cpu().detach().numpy())
            vt_list.extend(yv.cpu().numpy())

    vp_a, vt_a = np.array(vp_list), np.array(vt_list)
    return {
        "loss": tot_loss / total,
        "acc": correct / total,
        "mae": float(np.mean(np.abs(vp_a - vt_a))),
        "rmse": float(np.sqrt(np.mean((vp_a - vt_a) ** 2))),
    }


def evaluate_test(model, X_te, y_dir_te, y_vol_te, device):
    model.eval()
    ds = OptionsDataset(X_te, y_dir_te, y_vol_te)
    loader = DataLoader(ds, batch_size=128, shuffle=False)
    all_logits, all_vp, all_yd, all_yv = [], [], [], []
    with torch.no_grad():
        for Xb, yd, yv in loader:
            dl, vp = model(Xb.to(device))
            all_logits.append(dl.cpu().numpy())
            all_vp.append(vp.cpu().numpy())
            all_yd.append(yd.numpy())
            all_yv.append(yv.numpy())

    logits = np.concatenate(all_logits)
    probs = softmax_np(logits)
    preds = probs.argmax(1)
    y_dir = np.concatenate(all_yd)
    y_vol = np.concatenate(all_yv)
    vp = np.concatenate(all_vp)

    acc = accuracy_score(y_dir, preds)
    f1m = f1_score(y_dir, preds, average="macro", zero_division=0)
    f1w = f1_score(y_dir, preds, average="weighted", zero_division=0)
    cm = confusion_matrix(y_dir, preds).tolist()
    try:
        auc = float(roc_auc_score(y_dir, probs[:, 1]))
    except Exception:
        auc = float("nan")
    report = classification_report(y_dir, preds, target_names=["DOWN", "UP"], zero_division=0)
    mae = float(np.mean(np.abs(y_vol - vp)))
    rmse = float(np.sqrt(np.mean((y_vol - vp) ** 2)))
    ss_res = np.sum((y_vol - vp) ** 2)
    ss_tot = np.sum((y_vol - y_vol.mean()) ** 2)
    r2 = float(1 - ss_res / (ss_tot + 1e-8))

    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1m, 4),
        "f1_weighted": round(f1w, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "vol_mae": round(mae, 6),
        "vol_rmse": round(rmse, 6),
        "vol_r2": round(r2, 4),
    }


def train(data=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if data is None:
        if not os.path.exists(PROCESSED_PATH):
            raise FileNotFoundError(f"Run preprocess.py first. {PROCESSED_PATH} not found.")
        with open(PROCESSED_PATH, "rb") as f:
            data = pickle.load(f)
        print(f"Loaded: {PROCESSED_PATH}")

    X_tr, y_dir_tr, y_vol_tr = data["X_tr"], data["y_dir_tr"], data["y_vol_tr"]
    X_val, y_dir_val, y_vol_val = data["X_val"], data["y_dir_val"], data["y_vol_val"]
    X_te, y_dir_te, y_vol_te = data["X_te"], data["y_dir_te"], data["y_vol_te"]
    feat_cols = data["feat_cols"]

    print(f"Train={len(X_tr)}  Val={len(X_val)}  Test={len(X_te)}  Features={len(feat_cols)}")

    tr_dl = DataLoader(OptionsDataset(X_tr, y_dir_tr, y_vol_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(OptionsDataset(X_val, y_dir_val, y_vol_val), batch_size=BATCH_SIZE)

    model = LSTMAttnModel(len(feat_cols), HIDDEN, LSTM_LAYERS, DROPOUT).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit_dir = nn.CrossEntropyLoss()
    crit_vol = nn.MSELoss()

    best_val = float("inf")
    patience_ctr = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, tr_dl, crit_dir, crit_vol, opt, device, training=True)
        vl = run_epoch(model, val_dl, crit_dir, crit_vol, None, device, training=False)
        sched.step()
        history.append({"epoch": epoch, "train": tr, "val": vl})

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{EPOCHS}  "
                  f"Train Loss={tr['loss']:.4f} Acc={tr['acc']:.3f}  "
                  f"Val Loss={vl['loss']:.4f} Acc={vl['acc']:.3f} MAE={vl['mae']:.4f}")

        if vl["loss"] < best_val:
            best_val = vl["loss"]
            patience_ctr = 0
            torch.save({
                "model_state": model.state_dict(),
                "feat_cols": feat_cols,
                "in_size": len(feat_cols),
                "hidden": HIDDEN,
                "layers": LSTM_LAYERS,
                "dropout": DROPOUT,
                "scaler": data["scaler"],
                "vol_mean": data["vol_mean"],
                "vol_std": data["vol_std"],
            }, CHECKPOINT_PATH)
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"Early stop at epoch {epoch}. Best val loss: {best_val:.4f}")
                break

    print("\nEvaluating on test set...")
    metrics = evaluate_test(model, X_te, y_dir_te, y_vol_te, device)

    print("\n" + "=" * 50)
    print("TEST METRICS")
    print("=" * 50)
    print(f"Accuracy       : {metrics['accuracy']:.4f}")
    print(f"F1 Macro       : {metrics['f1_macro']:.4f}")
    print(f"F1 Weighted    : {metrics['f1_weighted']:.4f}")
    print(f"ROC-AUC        : {metrics['roc_auc']:.4f}")
    print(f"Vol MAE        : {metrics['vol_mae']:.6f}")
    print(f"Vol RMSE       : {metrics['vol_rmse']:.6f}")
    print(f"Vol R2         : {metrics['vol_r2']:.4f}")
    print("=" * 50)
    print(metrics["classification_report"])

    save = {k: v for k, v in metrics.items() if k != "classification_report"}
    save["history"] = history
    with open(METRICS_PATH, "w") as f:
        json.dump(save, f, indent=2)

    print(f"Metrics saved  -> {METRICS_PATH}")
    print(f"Model saved    -> {CHECKPOINT_PATH}")
    return model, metrics


if __name__ == "__main__":
    train()
