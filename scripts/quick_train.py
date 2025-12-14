"""
Quick GPU XGBoost training using pandas+pyarrow (no cuDF/RAPIDS).
Reads parquet files from data/processed, trains a regressor, and saves model/metrics.
GPU enabled via XGBoost device=cuda.
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb


DATA_DIR = Path("/home/asus/Plaintext/data/processed")
FILES = ["portwatch_facts.parquet", "truck_od_facts.parquet"]
MODELS_DIR = Path("/home/asus/Plaintext/models")
SEED = 42


def load_data() -> pd.DataFrame:
    dfs = []
    for name in FILES:
        fp = DATA_DIR / name
        if not fp.exists():
            print(f"[WARN] Missing file: {fp}")
            continue
        df = pd.read_parquet(fp)
        df["__source"] = name
        dfs.append(df)
    if not dfs:
        raise FileNotFoundError("No parquet files found under data/processed")
    df = pd.concat(dfs, ignore_index=True)
    return df


def pick_label(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    candidates = ["surge_score", "target", "y", "label"]
    label_col: Optional[str] = None
    for c in candidates:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        # Create proxy label from numeric mean
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            raise ValueError("No numeric columns to create proxy label.")
        proxy = df[num_cols].mean(axis=1)
        proxy = (proxy - proxy.mean()) / (proxy.std() + 1e-6)
        df["surge_score"] = proxy
        label_col = "surge_score"
        print("[WARN] No explicit label found; using proxy surge_score from numeric mean.")
    return df, label_col


def select_features(df: pd.DataFrame, label_col: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    drop_substrings = ["id", "timestamp", "date", "port", "name"]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feat_cols = []
    for c in numeric_cols:
        if c == label_col:
            continue
        if any(substr in c.lower() for substr in drop_substrings):
            continue
        feat_cols.append(c)
    if not feat_cols:
        raise ValueError("No feature columns selected.")
    X = df[feat_cols].copy()
    y = df[label_col].astype(float)
    medians = X.median()
    X = X.fillna(medians)
    return X, y, feat_cols


def time_aware_split(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    ts_cols = [c for c in df.columns if ("timestamp" in c.lower() or "date" in c.lower())]
    if ts_cols:
        ts = pd.to_datetime(df[ts_cols[0]], errors="coerce")
        order = ts.sort_values().index.to_numpy()
    else:
        rng = np.random.default_rng(SEED)
        order = np.arange(len(df))
        rng.shuffle(order)
    split = int(0.8 * len(order))
    train_idx = order[:split]
    val_idx = order[split:]
    return train_idx, val_idx


def train_xgb(X_train, y_train, X_val, y_val, feature_names):
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_names)
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "max_depth": 6,
        "eta": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "seed": SEED,
    }
    num_round = 300
    evals = [(dtrain, "train"), (dval, "val")]
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=num_round,
        evals=evals,
        verbose_eval=50,
    )
    preds = booster.predict(dval)
    rmse = float(np.sqrt(np.mean((preds - y_val) ** 2)))
    return booster, rmse


def main():
    np.random.seed(SEED)
    df = load_data()
    print("Schema:")
    print(df.dtypes)
    print(f"Total rows: {len(df)}")

    df, label_col = pick_label(df)
    X, y, feat_cols = select_features(df, label_col)
    train_idx, val_idx = time_aware_split(df)
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    booster, rmse = train_xgb(X_train, y_train, X_val, y_val, feat_cols)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "quick_xgb.json"
    booster.save_model(model_path)
    metrics = {
        "rmse": rmse,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_features": len(feat_cols),
        "feature_names": feat_cols,
        "label": label_col,
    }
    metrics_path = MODELS_DIR / "quick_xgb_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Saved model to {model_path}")
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()
"""
Quick GPU XGBoost training using pandas+pyarrow (no cuDF/RAPIDS).
Reads parquet files from data/processed, trains a regressor, and saves model/metrics.
GPU enabled via XGBoost device=cuda.
"""

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import xgboost as xgb


DATA_DIR = Path("/home/asus/Plaintext/data/processed")
FILES = ["portwatch_facts.parquet", "truck_od_facts.parquet"]
MODELS_DIR = Path("/home/asus/Plaintext/models")
SEED = 42


def load_data() -> pd.DataFrame:
    dfs = []
    for name in FILES:
        fp = DATA_DIR / name
        if not fp.exists():
            print(f"[WARN] Missing file: {fp}")
            continue
        df = pd.read_parquet(fp)
        df["__source"] = name
        dfs.append(df)
    if not dfs:
        raise FileNotFoundError("No parquet files found under data/processed")
    df = pd.concat(dfs, ignore_index=True)
    return df


def pick_label(df: pd.DataFrame) -> (pd.DataFrame, str):
    candidates = ["surge_score", "target", "y", "label"]
    label_col: Optional[str] = None
    for c in candidates:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        # Create proxy label from numeric mean
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            raise ValueError("No numeric columns to create proxy label.")
        proxy = df[num_cols].mean(axis=1)
        proxy = (proxy - proxy.mean()) / (proxy.std() + 1e-6)
        df["surge_score"] = proxy
        label_col = "surge_score"
        print("[WARN] No explicit label found; using proxy surge_score from numeric mean.")
    return df, label_col


def select_features(df: pd.DataFrame, label_col: str) -> (pd.DataFrame, pd.Series, List[str]):
    drop_substrings = ["id", "timestamp", "date", "port", "name"]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feat_cols = []
    for c in numeric_cols:
        if c == label_col:
            continue
        if any(substr in c.lower() for substr in drop_substrings):
            continue
        feat_cols.append(c)
    if not feat_cols:
        raise ValueError("No feature columns selected.")
    X = df[feat_cols].copy()
    y = df[label_col].astype(float)
    medians = X.median()
    X = X.fillna(medians)
    return X, y, feat_cols


def time_aware_split(df: pd.DataFrame):
    ts_cols = [c for c in df.columns if ("timestamp" in c.lower() or "date" in c.lower())]
    if ts_cols:
        ts = pd.to_datetime(df[ts_cols[0]], errors="coerce")
        order = ts.sort_values().index
    else:
        rng = np.random.default_rng(SEED)
        order = np.arange(len(df))
        rng.shuffle(order)
    split = int(0.8 * len(order))
    train_idx = order[:split]
    val_idx = order[split:]
    return train_idx, val_idx


def train_xgb(X_train, y_train, X_val, y_val, feature_names):
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_names)
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "max_depth": 6,
        "eta": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "seed": SEED,
    }
    num_round = 300
    evals = [(dtrain, "train"), (dval, "val")]
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=num_round,
        evals=evals,
        verbose_eval=50,
    )
    preds = booster.predict(dval)
    rmse = float(np.sqrt(np.mean((preds - y_val) ** 2)))
    return booster, rmse


def main():
    np.random.seed(SEED)
    df = load_data()
    print("Schema:")
    print(df.dtypes)
    print(f"Total rows: {len(df)}")

    df, label_col = pick_label(df)
    X, y, feat_cols = select_features(df, label_col)
    train_idx, val_idx = time_aware_split(df)
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    booster, rmse = train_xgb(X_train, y_train, X_val, y_val, feat_cols)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "quick_xgb.json"
    booster.save_model(model_path)
    metrics = {
        "rmse": rmse,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_features": len(feat_cols),
        "feature_names": feat_cols,
        "label": label_col,
    }
    metrics_path = MODELS_DIR / "quick_xgb_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Saved model to {model_path}")
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()

