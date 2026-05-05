from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASE_CSV = ROOT / "kapt_base_20260501.csv"
OUT_CSV = ROOT / "complex_labels_starter.csv"


def main() -> None:
    if not BASE_CSV.exists():
        raise FileNotFoundError(f"기본 데이터가 없습니다: {BASE_CSV}")

    df = pd.read_csv(BASE_CSV)
    use = df.sample(min(3000, len(df)), random_state=42).copy()

    rng = np.random.default_rng(42)
    use["network_separation"] = rng.choice(["완전", "부분", "미이행"], size=len(use), p=[0.25, 0.45, 0.30])
    use["incident_count"] = rng.choice([0, 1, 2, 3], size=len(use), p=[0.68, 0.22, 0.07, 0.03])
    use["kisa_cert"] = rng.choice(["취득", "미취득"], size=len(use), p=[0.35, 0.65])
    use["cve_score"] = rng.uniform(2.0, 9.5, size=len(use)).round(1)
    use["risk_grade_label"] = pd.NA
    use["notes"] = "라벨 입력 필요"

    out = use[
        [
            "apt_code",
            "apt_name",
            "sido",
            "sigungu",
            "network_separation",
            "incident_count",
            "kisa_cert",
            "households",
            "completion_year",
            "cve_score",
            "home_network",
            "risk_grade_label",
            "notes",
        ]
    ].copy()
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"wrote: {OUT_CSV} ({len(out)} rows)")


if __name__ == "__main__":
    main()
