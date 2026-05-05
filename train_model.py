from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "data" / "complex_labels.csv"
MODEL_PATH = ROOT / "models" / "risk_model.pkl"

NUMERIC_COLS = ["incident_count", "households", "completion_year", "cve_score"]
CATEGORICAL_COLS = ["network_separation", "kisa_cert", "home_network"]
TARGET_COL = "risk_grade_label"


def main() -> None:
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"학습 CSV가 없습니다: {TRAIN_CSV}")

    df = pd.read_csv(TRAIN_CSV)
    required = set(NUMERIC_COLS + CATEGORICAL_COLS + [TARGET_COL])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"학습 CSV 필수 컬럼 누락: {missing}")

    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").astype("Int64")
    df = df[df[TARGET_COL].between(1, 5, inclusive="both")]
    if len(df) < 50:
        raise ValueError("학습 데이터가 너무 적습니다. 최소 50행 이상 권장")

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df[TARGET_COL].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
    )

    model = Pipeline([("prep", preprocessor), ("clf", clf)])
    model.fit(x_train, y_train)

    pred = model.predict(x_test)
    report = classification_report(y_test, pred, digits=3)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "target_col": TARGET_COL,
        "n_rows": int(len(df)),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print(f"saved model: {MODEL_PATH}")
    print(f"train rows: {len(x_train)}, test rows: {len(x_test)}")
    print(report)


if __name__ == "__main__":
    main()
