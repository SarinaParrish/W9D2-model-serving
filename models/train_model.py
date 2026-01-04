from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

OUT_PATH = Path("models/baseline.joblib")


def main() -> None:
    """
    Train a tiny 2-feature LogisticRegression model and save it to baseline.joblib.
    This is intentionally simple for the assignment.
    """
    rng = np.random.default_rng(42)

    # Synthetic training data with 2 features
    X = rng.normal(size=(600, 2))

    # Create a learnable target signal
    # (a noisy linear rule)
    y = (1.2 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(scale=0.6, size=600) > 0).astype(int)

    model = LogisticRegression()
    model.fit(X, y)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT_PATH)

    print(f"✅ Saved model to: {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
