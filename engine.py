# -*- coding: utf-8 -*-
"""최종 로직 반영: 취약점 점수 + FAIR(TEF/CS) 기반 침해확률."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# 문서 예시: 미이행, 1건, 미취득, 600, 코맥스, 개방형 → 78점 근처
CURRENT_YEAR = datetime.now().year
BASE_TEF = 0.036

NETWORK_CS = {"완전": 0.4, "부분": 0.2, "미이행": 0.0}
KISA_CS = {"취득": 0.3, "미취득": 0.0}
MODEL_PATH = Path(__file__).resolve().parent / "models" / "risk_model.pkl"


def _vulnerability_age_points(completion_year: int) -> float:
    years_old = max(0, CURRENT_YEAR - int(completion_year))
    if years_old >= 20:
        return 25.0
    if years_old >= 10:
        return 12.0
    return 0.0


def _cs_age_component(completion_year: int) -> float:
    years_old = max(0, CURRENT_YEAR - int(completion_year))
    if years_old <= 5:
        return 0.3
    if years_old <= 15:
        return 0.15
    return 0.0


SHAP_TEMPLATE = {
    "CVE 점수": 0.40,
    "홈네트워크 유무": 0.20,
    "KISA 인증 여부": 0.15,
    "인프라 노후도(준공연도)": 0.25,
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
    network_separation: str  # 완전 / 부분 / 미이행 (CS 산정용)
    incident_count: int
    kisa_cert: str  # 취득 / 미취득
    households: int
    completion_year: int
    cve_score: float  # 0~10
    home_network: str  # 있음 / 없음


def compute_raw_contributions(inp: RiskInput) -> dict[str, float]:
    cve_points = float(np.clip(inp.cve_score, 0.0, 10.0) * 4.0)  # 0~40
    kisa_points = 15.0 if inp.kisa_cert == "미취득" else 0.0
    home_points = 20.0 if inp.home_network == "있음" else 0.0
    infra_age = _vulnerability_age_points(int(inp.completion_year))
    return {
        "CVE 점수": cve_points,
        "KISA 인증 여부": kisa_points,
        "홈네트워크 유무": home_points,
        "인프라 노후도(준공연도)": float(infra_age),
    }


def _interaction_penalty(inp: RiskInput) -> float:
    return 0.0


def _tef_weight_by_vuln_score(vuln_score: float) -> float:
    if vuln_score <= 33:
        return 1.0
    if vuln_score <= 66:
        return 1.5
    return 2.0


def _tef_weight_by_incidents(incident_count: int) -> float:
    if incident_count <= 0:
        return 1.0
    if incident_count == 1:
        return 1.5
    return 2.0


def _score_from_grade(grade: int) -> float:
    return float(np.clip(10 + (int(grade) - 1) * 20, 0, 100))


@lru_cache(maxsize=1)
def load_trained_model() -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None
    try:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _predict_with_model(inp: RiskInput) -> dict[str, Any] | None:
    bundle = load_trained_model()
    if not bundle:
        return None
    model = bundle.get("model")
    if model is None:
        return None
    row = {
        "network_separation": inp.network_separation,
        "incident_count": inp.incident_count,
        "kisa_cert": inp.kisa_cert,
        "households": inp.households,
        "completion_year": inp.completion_year,
        "cve_score": inp.cve_score,
        "home_network": inp.home_network,
    }
    try:
        import pandas as pd

        x = pd.DataFrame([row])
        pred_grade = int(model.predict(x)[0])
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x)[0]
            classes = np.array(model.classes_, dtype=float)
            expected_grade = float(np.dot(classes, proba))
            score = _score_from_grade(int(round(expected_grade)))
            confidence = float(np.max(proba))
        else:
            score = _score_from_grade(pred_grade)
            confidence = None
        return {
            "score": score,
            "grade": pred_grade,
            "confidence": confidence,
            "model_rows": bundle.get("n_rows"),
        }
    except Exception:
        return None


def fair_attack_probability(inp: RiskInput, vulnerability_score: float) -> dict[str, float]:
    """P(침해) = TEF × (1 - CS)."""
    tef = (
        BASE_TEF
        * _tef_weight_by_vuln_score(vulnerability_score)
        * _tef_weight_by_incidents(inp.incident_count)
    )
    cs = (
        NETWORK_CS.get(inp.network_separation, 0.0)
        + KISA_CS.get(inp.kisa_cert, 0.0)
        + _cs_age_component(inp.completion_year)
    )
    cs = float(np.clip(cs, 0.0, 1.0))
    p = float(np.clip(tef * (1.0 - cs), 0.0, 1.0))
    return {"tef": tef, "cs": cs, "probability": p}


def risk_score(inp: RiskInput, use_ml: bool = True) -> dict[str, Any]:
    parts = compute_raw_contributions(inp)
    inter = _interaction_penalty(inp)
    combined = sum(parts.values()) + inter
    score = float(np.clip(combined, 0.0, 100.0))
    score_source = "rule"
    ml_confidence = None
    ml_rows = None

    if use_ml:
        ml_pred = _predict_with_model(inp)
        if ml_pred is not None:
            score = float(np.clip(ml_pred["score"], 0.0, 100.0))
            score_source = "ml"
            ml_confidence = ml_pred.get("confidence")
            ml_rows = ml_pred.get("model_rows")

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
    uw = {
        1: "자동 인수",
        2: "자동 인수",
        3: "조건부 인수 (보안 조치 요구)",
        4: "거절 또는 고위험 특별 요율",
        5: "거절 또는 고위험 특별 요율",
    }[g]
    return {
        "score": round(score, 1),
        "grade": g,
        "contributions": parts,
        "interaction": inter,
        "shap_percent": shap_pct,
        "grade_label": f"{g}등급",
        "underwriting_decision": uw,
        "score_source": score_source,
        "ml_confidence": ml_confidence,
        "ml_train_rows": ml_rows,
    }


def validate_input(inp: RiskInput) -> list[str]:
    errs: list[str] = []
    if inp.network_separation not in NETWORK_CS:
        errs.append("망 분리 여부는 완전/부분/미이행 중 선택")
    if inp.kisa_cert not in KISA_CS:
        errs.append("KISA 인증은 취득/미취득 중 선택")
    if inp.home_network not in {"있음", "없음"}:
        errs.append("홈네트워크 유무는 있음/없음 중 선택")
    if inp.cve_score < 0 or inp.cve_score > 10:
        errs.append("CVE 점수는 0~10 범위")
    if inp.households < 1 or inp.households > 50_000:
        errs.append("세대 수는 1~50,000 범위")
    if inp.completion_year < 1970 or inp.completion_year > CURRENT_YEAR + 1:
        errs.append(f"준공연도는 1970~{CURRENT_YEAR + 1} 범위")
    if inp.incident_count < 0 or inp.incident_count > 500:
        errs.append("사고 이력 건수는 0~500")
    return errs
