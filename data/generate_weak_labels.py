from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import RiskInput, risk_score  # noqa: E402


STARTER_CSV = Path(__file__).resolve().parent / "complex_labels_starter.csv"
OUT_CSV = Path(__file__).resolve().parent / "complex_labels.csv"


def weak_grade(row: pd.Series) -> int:
    inp = RiskInput(
        network_separation=str(row["network_separation"]),
        incident_count=int(row["incident_count"]),
        kisa_cert=str(row["kisa_cert"]),
        households=int(row["households"]),
        completion_year=int(row["completion_year"]),
        cve_score=float(row["cve_score"]),
        home_network=str(row["home_network"]),
    )
    return int(risk_score(inp, use_ml=False)["grade"])


def main() -> None:
    if not STARTER_CSV.exists():
        raise FileNotFoundError(f"starter 데이터가 없습니다: {STARTER_CSV}")
    df = pd.read_csv(STARTER_CSV)
    df["risk_grade_label"] = df.apply(weak_grade, axis=1)
    df["notes"] = "약지도 라벨(규칙 기반 자동생성) - 실제 라벨로 교체 권장"
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"wrote: {OUT_CSV} ({len(df)} rows)")


if __name__ == "__main__":
    main()
