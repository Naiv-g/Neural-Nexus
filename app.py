import os
import json
import pickle
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CHECKPOINT_PATH = "data/model.pt"
METRICS_PATH = "data/metrics.json"
SEQ_LEN = 30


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

    def forward(self, x):
        x = self.input_proj(x)
        out, _ = self.lstm(x)
        out = self.norm(out)
        w = torch.softmax(self.attn(out).squeeze(-1), dim=1)
        ctx = (out * w.unsqueeze(-1)).sum(dim=1)
        return self.dir_head(self.drop(ctx)), self.vol_head(self.drop(ctx)).squeeze(-1)


def load_model():
    if not os.path.exists(CHECKPOINT_PATH):
        return None, None
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
    m = LSTMAttnModel(ckpt["in_size"], ckpt["hidden"], ckpt["layers"], ckpt["dropout"])
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m, ckpt


def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


def preprocess_uploaded_csv(path, feat_cols, scaler):
    df = pd.read_csv(path, low_memory=False)

    df.columns = [c.upper().strip() for c in df.columns]
    df["OPTION_TYP"] = df["OPTION_TYP"].str.upper().str.strip()
    df["SYMBOL"] = df["SYMBOL"].str.upper().str.strip()

    df = df[df["OPTION_TYP"].isin(["CE", "PE"])]
    df = df[df["STRIKE_PR"] > 0]
    df = df[df["CLOSE"] > 0]

    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "CONTRACTS", "VAL_INLAKH", "OPEN_INT", "CHG_IN_OI"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "TIMESTAMP" in df.columns:
        df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], format="%d-%b-%Y", errors="coerce")
        df = df.dropna(subset=["TIMESTAMP"])

    calls = df[df["OPTION_TYP"] == "CE"].groupby("TIMESTAMP").agg(
        call_oi=("OPEN_INT", "sum"),
        call_oi_change=("CHG_IN_OI", "sum"),
        call_volume=("CONTRACTS", "sum"),
        call_val=("VAL_INLAKH", "sum"),
        call_close=("CLOSE", "mean"),
    ).reset_index()

    puts = df[df["OPTION_TYP"] == "PE"].groupby("TIMESTAMP").agg(
        put_oi=("OPEN_INT", "sum"),
        put_oi_change=("CHG_IN_OI", "sum"),
        put_volume=("CONTRACTS", "sum"),
        put_val=("VAL_INLAKH", "sum"),
        put_close=("CLOSE", "mean"),
    ).reset_index()

    ts = calls.merge(puts, on="TIMESTAMP", how="inner").sort_values("TIMESTAMP").reset_index(drop=True)

    ts["total_oi"] = ts["call_oi"] + ts["put_oi"]
    ts["pcr"] = ts["put_oi"] / (ts["call_oi"] + 1)
    ts["total_volume"] = ts["call_volume"] + ts["put_volume"]
    ts["vol_ratio"] = ts["call_volume"] / (ts["put_volume"] + 1)
    ts["net_oi_change"] = ts["call_oi_change"] - ts["put_oi_change"]
    ts["straddle"] = ts["call_close"] + ts["put_close"]
    ts["pcr_ma5"] = ts["pcr"].rolling(5, min_periods=1).mean()
    ts["pcr_ma10"] = ts["pcr"].rolling(10, min_periods=1).mean()
    ts["oi_ma5"] = ts["total_oi"].rolling(5, min_periods=1).mean()
    ts["vol_ma5"] = ts["total_volume"].rolling(5, min_periods=1).mean()
    ts["call_oi_buildup"] = ts["call_oi"].diff(5).fillna(0)
    ts["put_oi_buildup"] = ts["put_oi"].diff(5).fillna(0)

    for col in feat_cols:
        if col not in ts.columns:
            ts[col] = 0.0

    if len(ts) < SEQ_LEN:
        return None, f"Need at least {SEQ_LEN} rows. Got {len(ts)}."

    seq = ts[feat_cols].values[-SEQ_LEN:].astype(np.float32)
    seq_scaled = np.clip(scaler.transform(seq), -5, 5)
    return seq_scaled, None


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NIFTY / BANKNIFTY Options ML")
        self.geometry("520x620")
        self.resizable(False, False)
        self.configure(bg="#f0f4f8")
        self.model, self.ckpt = load_model()
        self._build()
        self._show_metrics()

    def _label(self, parent, text, bold=False, size=10, color="#1e293b"):
        font = ("Segoe UI", size, "bold" if bold else "normal")
        return tk.Label(parent, text=text, font=font, bg=parent.cget("bg"), fg=color)

    def _build(self):
        header = tk.Frame(self, bg="#1e40af", pady=18)
        header.pack(fill="x")
        tk.Label(header, text="NIFTY / BANKNIFTY Options ML",
                 font=("Segoe UI", 14, "bold"), bg="#1e40af", fg="white").pack()
        tk.Label(header, text="Direction + Volatility Predictor",
                 font=("Segoe UI", 9), bg="#1e40af", fg="#bfdbfe").pack()

        status_color = "#15803d" if self.model else "#b91c1c"
        status_text = "Model loaded" if self.model else "No model — run train_model.py first"
        tk.Label(self, text=f"Status: {status_text}",
                 font=("Segoe UI", 9), bg="#f0f4f8", fg=status_color).pack(pady=(10, 0))

        self.metrics_frame = tk.LabelFrame(self, text="  Model Metrics (Test Set)  ",
                                           font=("Segoe UI", 10, "bold"),
                                           bg="#f0f4f8", fg="#1e40af", padx=16, pady=10)
        self.metrics_frame.pack(fill="x", padx=20, pady=(10, 6))

        sep = tk.Frame(self, height=1, bg="#cbd5e1")
        sep.pack(fill="x", padx=20, pady=6)

        pred_frame = tk.LabelFrame(self, text="  Predict from CSV  ",
                                   font=("Segoe UI", 10, "bold"),
                                   bg="#f0f4f8", fg="#1e40af", padx=16, pady=10)
        pred_frame.pack(fill="x", padx=20, pady=6)

        tk.Button(pred_frame, text="Upload Options Chain CSV",
                  font=("Segoe UI", 10, "bold"), bg="#1e40af", fg="white",
                  activebackground="#1d4ed8", bd=0, padx=12, pady=7,
                  cursor="hand2", command=self._upload).pack(anchor="w")

        self.file_var = tk.StringVar(value="No file selected")
        tk.Label(pred_frame, textvariable=self.file_var,
                 font=("Segoe UI", 8), bg="#f0f4f8", fg="#64748b").pack(anchor="w", pady=(4, 8))

        self.result_frame = tk.Frame(pred_frame, bg="#f0f4f8")
        self.result_frame.pack(fill="x")

        tk.Label(self, text="Run order:  preprocess.py  ->  train_model.py  ->  app.py",
                 font=("Segoe UI", 8), bg="#f0f4f8", fg="#94a3b8").pack(side="bottom", pady=8)

    def _show_metrics(self):
        for w in self.metrics_frame.winfo_children():
            w.destroy()

        m = load_metrics()
        if not m:
            tk.Label(self.metrics_frame, text="No metrics found. Train the model first.",
                     font=("Segoe UI", 9), bg="#f0f4f8", fg="#94a3b8").pack(anchor="w")
            return

        rows = [
            ("Direction Accuracy", f"{m.get('accuracy', 0):.2%}", "#1d4ed8"),
            ("F1 Score (Macro)", f"{m.get('f1_macro', 0):.4f}", "#1d4ed8"),
            ("F1 Score (Weighted)", f"{m.get('f1_weighted', 0):.4f}", "#1d4ed8"),
            ("ROC-AUC", f"{m.get('roc_auc', 0):.4f}", "#7c3aed"),
            ("Volatility MAE", f"{m.get('vol_mae', 0):.6f}", "#b45309"),
            ("Volatility RMSE", f"{m.get('vol_rmse', 0):.6f}", "#b45309"),
            ("Volatility R2", f"{m.get('vol_r2', 0):.4f}", "#15803d"),
        ]

        for label, val, color in rows:
            row = tk.Frame(self.metrics_frame, bg="#f0f4f8")
            row.pack(fill="x", pady=2)
            tk.Label(row, text=label, font=("Segoe UI", 9), bg="#f0f4f8",
                     fg="#475569", width=22, anchor="w").pack(side="left")
            tk.Label(row, text=val, font=("Segoe UI", 9, "bold"),
                     bg="#f0f4f8", fg=color).pack(side="left")

        cm = m.get("confusion_matrix")
        if cm:
            tk.Label(self.metrics_frame, text="Confusion Matrix  (rows=Actual, cols=Predicted):",
                     font=("Segoe UI", 8), bg="#f0f4f8", fg="#64748b").pack(anchor="w", pady=(8, 2))
            labels = ["DOWN", "UP"]
            header_row = tk.Frame(self.metrics_frame, bg="#f0f4f8")
            header_row.pack(anchor="w")
            tk.Label(header_row, text="        ", font=("Consolas", 9), bg="#f0f4f8").pack(side="left")
            for lbl in labels:
                tk.Label(header_row, text=f"Pred {lbl:>4}", font=("Consolas", 9, "bold"),
                         bg="#f0f4f8", fg="#334155", width=12).pack(side="left")
            for r, row_data in enumerate(cm):
                row_f = tk.Frame(self.metrics_frame, bg="#f0f4f8")
                row_f.pack(anchor="w")
                tk.Label(row_f, text=f"Act {labels[r]:>4}", font=("Consolas", 9, "bold"),
                         bg="#f0f4f8", fg="#334155", width=9).pack(side="left")
                for c_i, val in enumerate(row_data):
                    bg = "#dcfce7" if r == c_i else "#fee2e2"
                    tk.Label(row_f, text=str(val), font=("Consolas", 9, "bold"),
                             bg=bg, fg="#1e293b", width=12, relief="flat", pady=2).pack(side="left", padx=1)

    def _upload(self):
        if not self.model:
            messagebox.showwarning("No Model", "Train the model first using train_model.py")
            return

        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not path:
            return

        self.file_var.set(os.path.basename(path))

        feat_cols = self.ckpt["feat_cols"]
        scaler = self.ckpt["scaler"]
        vol_mean = self.ckpt["vol_mean"]
        vol_std = self.ckpt["vol_std"]

        seq, err = preprocess_uploaded_csv(path, feat_cols, scaler)
        if err:
            messagebox.showerror("Error", err)
            return

        X = torch.tensor(seq[np.newaxis], dtype=torch.float32)
        with torch.no_grad():
            dl, vp = self.model(X)

        probs = torch.softmax(dl[0], dim=0).numpy()
        direction = "UP" if probs[1] > probs[0] else "DOWN"
        confidence = float(max(probs))
        iv_change = float(vp.numpy()[0]) * vol_std + vol_mean
        signal = "HIGH" if confidence >= 0.70 else "MEDIUM" if confidence >= 0.55 else "LOW"

        for w in self.result_frame.winfo_children():
            w.destroy()

        dir_color = "#15803d" if direction == "UP" else "#b91c1c"
        sig_color = "#15803d" if signal == "HIGH" else "#b45309" if signal == "MEDIUM" else "#b91c1c"

        results = [
            ("Predicted Direction", f"{direction}", dir_color),
            ("Confidence", f"{confidence:.1%}", "#1d4ed8"),
            ("Signal Strength", signal, sig_color),
            ("Prob UP", f"{probs[1]:.4f}", "#15803d"),
            ("Prob DOWN", f"{probs[0]:.4f}", "#b91c1c"),
            ("IV Change (est.)", f"{iv_change:.5f}", "#7c3aed"),
        ]

        for label, val, color in results:
            row = tk.Frame(self.result_frame, bg="#f0f4f8")
            row.pack(fill="x", pady=2)
            tk.Label(row, text=label, font=("Segoe UI", 9), bg="#f0f4f8",
                     fg="#475569", width=20, anchor="w").pack(side="left")
            tk.Label(row, text=val, font=("Segoe UI", 9, "bold"),
                     bg="#f0f4f8", fg=color).pack(side="left")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    App().mainloop()
