# -*- coding: utf-8 -*-
"""단지 입력 → 위험도 점수(0~100), 등급, SHAP 유사 기여도分解.

문서(리스크관리대회)의 6개 변수·등급 구간·예시(78점 4등급)에 맞게 보정한 투명한 스코어링.
실제 XGBoost 학습 데이터가 없으므로, 동일 입력 시 재현 가능한 결정론적 모델로 근사한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# 문서 예시: 미이행, 1건, 미취득, 600, 코맥스, 개방형 → 78점 근처
NETWORK_MAP = {"완전": 0.0, "부분": 18.0, "미이행": 34.0}
INCIDENT_WEIGHT_PER_CASE = 12.0
KISA_DELTA = {"취득": -14.0, "미취득": 11.0}
# 세대 수: 공격 표면 — 1000세대 근처에서 완만히 포화
HOUSEHOLD_CAP = 22.0


def _household_score(n: int) -> float:
    x = float(max(0, n))
    return HOUSEHOLD_CAP * (1.0 - np.exp(-x / 950.0))


VENDOR_ADJ = {
    "코맥스": 4.0,
    "코콤": 2.0,
    "현대통신": 2.0,
    "기타": 3.0,
}
PLATFORM_ADJ = {"개방형": 6.0, "폐쇄형": 0.0}

# SHAP 바 차트용 — 문서상 비중(40/25/20/10/3/2)을 기여도 정규화에 사용
SHAP_TEMPLATE = {
    "망 분리 여부": 0.40,
    "사고 이력": 0.20,
    "KISA 인증": 0.03,
    "세대 수": 0.25,
    "월패드 제조사": 0.02,
    "플랫폼 유형": 0.10,
}

GRADE_BANDS = [
    (0, 20, 1),
    (21, 40, 2),
    (41, 60, 3),
    (61, 80, 4),
    (81, 100, 5),
]


def grade_from_score(score: float) -> int:
    s = int(round(float(np.clip(score, 0, 100))))
    for lo, hi, g in GRADE_BANDS:
        if lo <= s <= hi:
            return g
    return 5


def base_premium_per_household_yearly_krw(grade: int) -> float:
    """3등급 기준 약 30만원/세대/년 (문서)."""
    base = 300_000.0
    adj = {1: -0.20, 2: -0.10, 3: 0.0, 4: 0.30, 5: 0.40}
    return base * (1.0 + adj.get(grade, 0))


@dataclass
class RiskInput:
    network_separation: str  # 완전 / 부분 / 미이행
    incident_count: int
    kisa_cert: str  # 취득 / 미취득
    households: int
    vendor: str
    platform: str  # 개방형 / 폐쇄형


def compute_raw_contributions(inp: RiskInput) -> dict[str, float]:
    net = NETWORK_MAP.get(inp.network_separation, 28.0)
    inc = INCIDENT_WEIGHT_PER_CASE * max(0, int(inp.incident_count))
    kisa = KISA_DELTA.get(inp.kisa_cert, 8.0)
    hh = _household_score(int(inp.households))
    ven = VENDOR_ADJ.get(inp.vendor, VENDOR_ADJ["기타"])
    plat = PLATFORM_ADJ.get(inp.platform, 5.0)
    return {
        "망 분리 여부": float(net),
        "사고 이력": float(inc),
        "KISA 인증": float(kisa),
        "세대 수": float(hh),
        "월패드 제조사": float(ven),
        "플랫폼 유형": float(plat),
    }


def _interaction_penalty(inp: RiskInput) -> float:
    """고위험 조합: 망분리 미흡 + 개방형 등."""
    pen = 0.0
    if inp.network_separation == "미이행" and inp.platform == "개방형":
        pen += 6.0
    if inp.network_separation != "완전" and inp.kisa_cert == "미취득":
        pen += 4.0
    if inp.incident_count >= 2 and inp.kisa_cert == "미취득":
        pen += 5.0
    return pen


def risk_score(inp: RiskInput) -> dict[str, Any]:
    parts = compute_raw_contributions(inp)
    inter = _interaction_penalty(inp)
    combined = sum(parts.values()) + inter
    # 0~100 스케일: 문서 예시(미이행·1건·미취득·600·코맥스·개방) ≈ 78점 근처로 보정
    score = float(np.clip(9.0 + combined * 0.79, 0.0, 100.0))

    # SHAP 근사: 원시 기여에 템플릿 가중을 곱해 시각적 비중이 문서와 유사하도록
    tmpl_sum = sum(SHAP_TEMPLATE.values())
    shap_like: dict[str, float] = {}
    for k, v in parts.items():
        w = SHAP_TEMPLATE[k] / tmpl_sum
        shap_like[k] = abs(v * w) + 0.01
    if inter > 0:
        shap_like["조합 리스크(상호작용)"] = inter

    ssum = sum(shap_like.values()) or 1.0
    shap_pct = {k: 100.0 * val / ssum for k, val in shap_like.items()}

    g = grade_from_score(score)
    return {
        "score": round(score, 1),
        "grade": g,
        "contributions": parts,
        "interaction": inter,
        "shap_percent": shap_pct,
        "grade_label": f"{g}등급",
    }


def validate_input(inp: RiskInput) -> list[str]:
    errs: list[str] = []
    if inp.network_separation not in NETWORK_MAP:
        errs.append("망 분리 여부는 완전/부분/미이행 중 선택")
    if inp.kisa_cert not in KISA_DELTA:
        errs.append("KISA 인증은 취득/미취득 중 선택")
    if inp.vendor not in VENDOR_ADJ:
        errs.append("월패드 제조사는 코맥스/코콤/현대통신/기타 중 선택")
    if inp.platform not in PLATFORM_ADJ:
        errs.append("플랫폼은 개방형/폐쇄형 중 선택")
    if inp.households < 1 or inp.households > 50_000:
        errs.append("세대 수는 1~50,000 범위")
    if inp.incident_count < 0 or inp.incident_count > 500:
        errs.append("사고 이력 건수는 0~500")
    return errs
