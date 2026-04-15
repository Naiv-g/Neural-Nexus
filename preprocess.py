import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

RAW_PATH = r"..\INDISnsefinance1\fobhav_noisy.csv"
OUT_PATH = "data/processed.pkl"
SEQ_LEN = 30

os.makedirs("data", exist_ok=True)

print("Step 1: Reading CSV in chunks (large file)...")
chunks = []
for chunk in pd.read_csv(RAW_PATH, chunksize=500_000, low_memory=False):
    chunk["INSTRUMENT"] = chunk["INSTRUMENT"].str.upper().str.strip()
    chunk["OPTION_TYP"] = chunk["OPTION_TYP"].str.upper().str.strip()
    chunk["SYMBOL"] = chunk["SYMBOL"].str.upper().str.strip()

    chunk = chunk[chunk["SYMBOL"].isin(["NIFTY", "BANKNIFTY"])]
    chunk = chunk[chunk["INSTRUMENT"].str.contains("OPT", na=False)]
    chunk = chunk[chunk["OPTION_TYP"].isin(["CE", "PE"])]
    chunk = chunk[chunk["STRIKE_PR"] > 0]
    chunk = chunk[chunk["CLOSE"] > 0]

    chunks.append(chunk)

df = pd.concat(chunks, ignore_index=True)
print(f"  Filtered rows: {len(df):,}")

print("Step 2: Parsing dates and cleaning...")
df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], format="%d-%b-%Y", errors="coerce")
df = df.dropna(subset=["TIMESTAMP"])
df = df.drop(columns=["Column_15"], errors="ignore")

for col in ["OPEN", "HIGH", "LOW", "CLOSE", "CONTRACTS", "VAL_INLAKH", "OPEN_INT", "CHG_IN_OI"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

print("Step 3: Aggregating per Symbol + Date...")
calls = df[df["OPTION_TYP"] == "CE"].groupby(["SYMBOL", "TIMESTAMP"]).agg(
    call_oi=("OPEN_INT", "sum"),
    call_oi_change=("CHG_IN_OI", "sum"),
    call_volume=("CONTRACTS", "sum"),
    call_val=("VAL_INLAKH", "sum"),
    call_close=("CLOSE", "mean"),
).reset_index()

puts = df[df["OPTION_TYP"] == "PE"].groupby(["SYMBOL", "TIMESTAMP"]).agg(
    put_oi=("OPEN_INT", "sum"),
    put_oi_change=("CHG_IN_OI", "sum"),
    put_volume=("CONTRACTS", "sum"),
    put_val=("VAL_INLAKH", "sum"),
    put_close=("CLOSE", "mean"),
).reset_index()

ts = calls.merge(puts, on=["SYMBOL", "TIMESTAMP"], how="inner")
ts = ts.sort_values(["SYMBOL", "TIMESTAMP"]).reset_index(drop=True)

print("Step 4: Feature engineering...")
ts["total_oi"] = ts["call_oi"] + ts["put_oi"]
ts["pcr"] = ts["put_oi"] / (ts["call_oi"] + 1)
ts["total_volume"] = ts["call_volume"] + ts["put_volume"]
ts["vol_ratio"] = ts["call_volume"] / (ts["put_volume"] + 1)
ts["net_oi_change"] = ts["call_oi_change"] - ts["put_oi_change"]
ts["straddle"] = ts["call_close"] + ts["put_close"]

ts["pcr_ma5"] = ts.groupby("SYMBOL")["pcr"].transform(lambda x: x.rolling(5, min_periods=1).mean())
ts["pcr_ma10"] = ts.groupby("SYMBOL")["pcr"].transform(lambda x: x.rolling(10, min_periods=1).mean())
ts["oi_ma5"] = ts.groupby("SYMBOL")["total_oi"].transform(lambda x: x.rolling(5, min_periods=1).mean())
ts["vol_ma5"] = ts.groupby("SYMBOL")["total_volume"].transform(lambda x: x.rolling(5, min_periods=1).mean())

ts["call_oi_buildup"] = ts.groupby("SYMBOL")["call_oi"].transform(lambda x: x.diff(5).fillna(0))
ts["put_oi_buildup"] = ts.groupby("SYMBOL")["put_oi"].transform(lambda x: x.diff(5).fillna(0))

ts["direction_label"] = ts.groupby("SYMBOL")["call_close"].transform(
    lambda x: (x.shift(-1) > x).astype(float)
)
ts["vol_target"] = ts.groupby("SYMBOL")["straddle"].transform(
    lambda x: x.pct_change().shift(-1)
)

ts = ts.dropna(subset=["direction_label", "vol_target"])
ts = ts.replace([np.inf, -np.inf], 0)
print(f"  Rows after feature engineering: {len(ts):,}")

FEATURES = [
    "call_oi", "put_oi", "total_oi", "pcr",
    "call_volume", "put_volume", "total_volume", "vol_ratio",
    "call_oi_change", "put_oi_change", "net_oi_change",
    "call_close", "put_close", "straddle",
    "pcr_ma5", "pcr_ma10", "oi_ma5", "vol_ma5",
    "call_oi_buildup", "put_oi_buildup",
    "call_val", "put_val",
]

print("Step 5: Creating sequences...")
all_X, all_dir, all_vol = [], [], []
for sym in ["NIFTY", "BANKNIFTY"]:
    s = ts[ts["SYMBOL"] == sym].sort_values("TIMESTAMP").reset_index(drop=True)
    for i in range(SEQ_LEN, len(s)):
        seq = s.iloc[i - SEQ_LEN:i][FEATURES].values.astype(np.float32)
        d = s.iloc[i]["direction_label"]
        v = s.iloc[i]["vol_target"]
        if not (np.isnan(seq).any() or np.isnan(d) or np.isnan(v)):
            all_X.append(seq)
            all_dir.append(int(d))
            all_vol.append(float(v))
    print(f"  {sym}: {len(s)} days, contributed sequences so far: {len(all_X)}")

X = np.array(all_X, dtype=np.float32)
y_dir = np.array(all_dir, dtype=np.int64)
y_vol = np.array(all_vol, dtype=np.float32)

print(f"  Total sequences: {len(X)}, Features: {X.shape[2]}")

print("Step 6: Train/Val/Test split and scaling...")
n = len(X)
t = int(n * 0.75)
v = int(n * 0.85)

X_tr, y_dir_tr, y_vol_tr = X[:t], y_dir[:t], y_vol[:t]
X_val, y_dir_val, y_vol_val = X[t:v], y_dir[t:v], y_vol[t:v]
X_te, y_dir_te, y_vol_te = X[v:], y_dir[v:], y_vol[v:]

scaler = StandardScaler()
X_tr_2d = X_tr.reshape(-1, X_tr.shape[2])
scaler.fit(X_tr_2d)

X_tr = np.clip(scaler.transform(X_tr.reshape(-1, X_tr.shape[2])).reshape(X_tr.shape), -5, 5).astype(np.float32)
X_val = np.clip(scaler.transform(X_val.reshape(-1, X_val.shape[2])).reshape(X_val.shape), -5, 5).astype(np.float32)
X_te = np.clip(scaler.transform(X_te.reshape(-1, X_te.shape[2])).reshape(X_te.shape), -5, 5).astype(np.float32)

vol_mean = float(y_vol_tr.mean())
vol_std = float(y_vol_tr.std() + 1e-8)
y_vol_tr = ((y_vol_tr - vol_mean) / vol_std).astype(np.float32)
y_vol_val = ((y_vol_val - vol_mean) / vol_std).astype(np.float32)
y_vol_te = ((y_vol_te - vol_mean) / vol_std).astype(np.float32)

payload = {
    "X_tr": X_tr, "y_dir_tr": y_dir_tr, "y_vol_tr": y_vol_tr,
    "X_val": X_val, "y_dir_val": y_dir_val, "y_vol_val": y_vol_val,
    "X_te": X_te, "y_dir_te": y_dir_te, "y_vol_te": y_vol_te,
    "feat_cols": FEATURES,
    "scaler": scaler,
    "vol_mean": vol_mean,
    "vol_std": vol_std,
    "ts_df": ts,
}

with open(OUT_PATH, "wb") as f:
    pickle.dump(payload, f)

print(f"\nDone!")
print(f"  Train : {len(X_tr)} sequences")
print(f"  Val   : {len(X_val)} sequences")
print(f"  Test  : {len(X_te)} sequences")
print(f"  Saved -> {OUT_PATH}")
