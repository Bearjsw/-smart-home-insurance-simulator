# -*- coding: utf-8 -*-
"""Monte Carlo 기반 연간 기대손실(ALE), 분위수, PML 근사.

문서 PHASE 2 Step 3 유형 A/B/C 및 1만 회 반복 구조를 단순화한 보험수리 모형.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class LossModelParams:
    """단지 연간 총손실(원) 분포 파라미터 — 위험도 점수에 연동."""

    # 침해 발생 시 유형 확률
    p_type_a: float = 0.60
    p_type_b: float = 0.30
    # 나머지 Type C

    def breach_probability(self, risk_score_0_100: float, control_strength: float) -> float:
        """하위호환: 앱에서 별도 확률을 넘기지 않을 때 사용."""
        v = float(np.clip(risk_score_0_100, 0, 100)) / 100.0
        cs = float(np.clip(control_strength, 0.3, 1.0))
        base = 0.01 + 0.36 * v
        return float(np.clip(base * (1.1 - 0.25 * cs), 0.005, 0.55))


def _sample_loss_one_event(
    rng: np.random.Generator,
    households: int,
    risk_score: float,
) -> float:
    """한 번의 침해 사건에 대한 단지 총손실(원) 샘플."""
    u = rng.random()
    h = max(1, int(households))
    scale = 1.0 + 0.6 * (risk_score / 100.0)

    if u < 0.60:
        # Type A: 영상 유출 — 세대당 위자료 분포
        per_h = float(rng.uniform(300_000, 400_000) * scale)
        exposed_share = rng.beta(2.5, 8.0)
        n_exp = max(1, int(h * float(exposed_share)))
        return float(per_h * n_exp)
    if u < 0.90:
        # Type B: 기기 오작동 — 재산·신체
        per_h = float(rng.uniform(500_000, 2_000_000) * scale)
        affected = max(1, int(h * float(rng.uniform(0.01, 0.06))))
        return float(per_h * affected)
    # Type C: 랜섬웨어 등 복구비
    return float(rng.uniform(50_000_000, 300_000_000) * scale)


def monte_carlo_annual_loss(
    risk_score_0_100: float,
    households: int,
    control_strength: float = 0.65,
    breach_probability_override: float | None = None,
    n_sims: int = 10_000,
    seed: int = 42,
) -> dict[str, float | pd.Series]:
    rng = np.random.default_rng(seed)
    p = (
        float(np.clip(breach_probability_override, 0.0, 1.0))
        if breach_probability_override is not None
        else LossModelParams().breach_probability(risk_score_0_100, control_strength)
    )
    totals = np.zeros(n_sims, dtype=np.float64)
    for i in range(n_sims):
        if rng.random() < p:
            # 복수 사건 가능성(저빈도): Poisson
            n_ev = rng.poisson(1.1)
            n_ev = max(1, n_ev)
            loss = 0.0
            for _ in range(n_ev):
                loss += _sample_loss_one_event(rng, households, risk_score_0_100)
            totals[i] = loss
        else:
            totals[i] = 0.0

    s = pd.Series(totals)
    q05, q50, q95 = s.quantile([0.05, 0.5, 0.95])
    pml = float(s.quantile(0.99))
    return {
        "ale_mean": float(s.mean()),
        "ale_median": float(q50),
        "ci_low_90": float(q05),
        "ci_high_90": float(q95),
        "pml_99": pml,
        "breach_prob_used": p,
        "series": s,
    }


def premium_from_ale(
    ale_mean: float,
    households: int,
    target_loss_ratio: float = 0.60,
    discount_factors: list[float] | None = None,
) -> dict[str, float]:
    """순보험료 = ALE / 목표손해율, 세대당 분담. 할인은 곱연산."""
    h = max(1, int(households))
    factors = discount_factors or []
    mult = 1.0
    for f in factors:
        mult *= 1.0 + f
    gross_pure = (ale_mean / max(0.05, target_loss_ratio)) * mult
    per_h_year = gross_pure / h
    per_h_month = per_h_year / 12.0
    return {
        "pure_premium_complex_yearly": float(gross_pure),
        "pure_premium_per_household_yearly": float(per_h_year),
        "pure_premium_per_household_monthly": float(per_h_month),
    }
