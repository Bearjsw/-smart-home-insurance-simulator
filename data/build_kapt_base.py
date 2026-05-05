from __future__ import annotations

from pathlib import Path

import pandas as pd


INPUT_XLSX = Path(r"c:\Users\USER\OneDrive\문서\카카오톡 받은 파일\20260501_단지_기본정보.xlsx")
OUTPUT_CSV = Path(__file__).resolve().parent / "kapt_base_20260501.csv"
SUMMARY_CSV = Path(__file__).resolve().parent / "kapt_base_20260501_summary.csv"


def parse_year(raw: object) -> int | None:
    if pd.isna(raw):
        return None
    s = str(raw).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 4:
        y = int(digits[:4])
        if 1970 <= y <= 2100:
            return y
    return None


def normalize_home_network(raw: object) -> str:
    if pd.isna(raw):
        return "미상"
    s = str(raw).strip()
    if s in {"유", "있음", "Y", "y", "Yes", "YES", "1", "예"}:
        return "있음"
    if s in {"무", "없음", "N", "n", "No", "NO", "0", "아니오"}:
        return "없음"
    return "미상"


def main() -> None:
    df = pd.read_excel(INPUT_XLSX, sheet_name="sheet1", header=1)

    work = pd.DataFrame(
        {
            "apt_code": df["단지코드"].astype(str).str.strip(),
            "apt_name": df["단지명"].astype(str).str.strip(),
            "sido": df["시도"].astype(str).str.strip(),
            "sigungu": df["시군구"].astype(str).str.strip(),
            "households": pd.to_numeric(df["세대수"], errors="coerce"),
            "completion_year": df["사용승인일"].apply(parse_year),
            "home_network": df["홈네트워크"].apply(normalize_home_network),
        }
    )

    work = work[work["apt_code"].str.startswith("A", na=False)].copy()
    work = work.dropna(subset=["households", "completion_year"])
    work["households"] = work["households"].astype(int)
    work["completion_year"] = work["completion_year"].astype(int)

    latest_year = pd.Timestamp.today().year
    work["infra_age_years"] = (latest_year - work["completion_year"]).clip(lower=0)
    work["old_10y_plus"] = work["infra_age_years"] >= 10
    work["old_20y_plus"] = work["infra_age_years"] >= 20

    work = work.sort_values(["sido", "sigungu", "apt_name"], ascending=[True, True, True])
    work.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(
        [
            {"metric": "total_complexes", "value": int(len(work))},
            {"metric": "home_network_yes", "value": int((work["home_network"] == "있음").sum())},
            {"metric": "home_network_yes_ratio", "value": round(float((work["home_network"] == "있음").mean()), 4)},
            {"metric": "old_20y_plus_count", "value": int(work["old_20y_plus"].sum())},
            {"metric": "old_20y_plus_ratio", "value": round(float(work["old_20y_plus"].mean()), 4)},
        ]
    )
    summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print(f"wrote: {OUTPUT_CSV}")
    print(f"wrote: {SUMMARY_CSV}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
