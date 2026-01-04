from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("models/baseline.joblib")


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python batch_infer.py data/input.csv data/predictions.csv")
        raise SystemExit(1)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python models/train_model.py"
        )

    df = pd.read_csv(in_path)

    required_cols = {"x1", "x2"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    model = joblib.load(MODEL_PATH)

    start = time.perf_counter()

    X = df[["x1", "x2"]].to_numpy()

    if hasattr(model, "predict_proba"):
        preds = model.predict_proba(X)[:, 1]
    else:
        preds = model.predict(X)

    df_out = df.copy()
    df_out["prediction"] = preds

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)

    elapsed = time.perf_counter() - start
    print(f"✅ Rows processed: {len(df_out)}")
    print(f"✅ Output written: {out_path}")
    print(f"⏱️ Time taken: {elapsed:.4f}s")


if __name__ == "__main__":
    main()
