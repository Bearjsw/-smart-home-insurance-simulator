# -*- coding: utf-8 -*-
"""스마트홈·IoT 단지 보안보험 — 리스크 평가 및 보험료 시뮬레이터 (Streamlit).

실행: pip install -r requirements.txt 후
     streamlit run app.py
"""
from __future__ import annotations

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="단지 스마트홈 보안보험 시뮬레이터", layout="wide")

try:
    from engine import (
        RiskInput,
        base_premium_per_household_yearly_krw,
        risk_score,
        validate_input,
    )
    from simulation import monte_carlo_annual_loss, premium_from_ale
except ModuleNotFoundError as e:
    st.error(
        f"**`{e.name}` 모듈을 찾을 수 없습니다.** "
        "`app.py`만 다른 폴더(예: 다운로드)에 두고 실행하면 안 됩니다."
    )
    st.info(
        "같은 폴더에 **engine.py**, **simulation.py**, **app.py**가 모두 있어야 합니다. "
        "OneDrive의 **smart-home-insurance-simulator** 폴더 전체에서 "
        "`run_web.bat`을 실행하거나, 그 폴더로 이동한 뒤 `streamlit run app.py`를 실행하세요."
    )
    st.stop()

st.title("아파트 단지 스마트홈·IoT 보안·개인정보 리스크 시뮬레이터")
st.caption(
    "리스크관리대회 자료의 PHASE(데이터·AI·보험료·지급) 구조를 반영한 출시 전 언더라이팅·요율 검증용 도구입니다. "
    "실제 사업용 모델이 아니라 의사결정·발표용 시뮬레이션입니다."
)

with st.sidebar:
    st.header("1. 단지 입력 (6개 변수)")
    net = st.selectbox("망 분리 여부", ["완전", "부분", "미이행"], index=2)
    incidents = st.number_input("과거 사고 이력 (건)", min_value=0, max_value=500, value=1)
    kisa = st.selectbox("KISA 인증(월패드·게이트웨이 등)", ["미취득", "취득"])
    households = st.number_input("세대 수", min_value=1, max_value=50000, value=600)
    vendor = st.selectbox("월패드 제조사", ["코맥스", "코콤", "현대통신", "기타"])
    platform = st.selectbox("플랫폼 유형", ["개방형", "폐쇄형"], index=0)

    st.divider()
    st.header("2. FAIR·통제 강도")
    control = st.slider(
        "보안 통제 강도 (CS, 0.3~1.0)",
        min_value=0.30,
        max_value=1.00,
        value=0.55,
        help="관리 점검, 로그 모니터링, 업데이트 정책 등을 종합한 주관적·정량 혼합 지표",
    )

    st.divider()
    st.header("3. 보험료 할인·할증 팩터 (PHASE 3)")
    st.markdown("해당 시 체크 (문서의 AI 실시간 갱신 팩터 예시)")
    f_kisa100 = st.checkbox("KISA 인증 기기 비율 100%에 근접", value=False)
    f_fw = st.checkbox("펌웨어 자동업데이트 정책 운영", value=False)
    f_mssp = st.checkbox("보안 전문 업체 관리 계약", value=False)
    f_old = st.checkbox("준공 10년 이상 노후 인프라", value=False)
    f_past = st.checkbox("과거 단지 단위 사고 이력(중대)", value=False)
    f_iot = st.checkbox("세대당 IoT 기기 50대 이상 다수", value=False)

    n_mc = st.number_input("Monte Carlo 반복 수", min_value=2000, max_value=50000, value=10000, step=1000)
    target_lr = st.slider("목표 손해율", min_value=0.35, max_value=0.85, value=0.60)

inp = RiskInput(net, int(incidents), kisa, int(households), vendor, platform)
errs = validate_input(inp)
if errs:
    st.error(" / ".join(errs))
    st.stop()

res = risk_score(inp)
discounts: list[float] = []
if f_kisa100:
    discounts.append(-0.15)
if f_fw:
    discounts.append(-0.10)
if f_mssp:
    discounts.append(-0.10)
if f_old:
    discounts.append(0.20)
if f_past:
    discounts.append(0.30)
if f_iot:
    discounts.append(0.15)

mc = monte_carlo_annual_loss(
    res["score"],
    inp.households,
    control_strength=control,
    n_sims=int(n_mc),
    seed=42,
)
prem_ale = premium_from_ale(
    mc["ale_mean"],
    inp.households,
    target_loss_ratio=target_lr,
    discount_factors=discounts,
)
std_prem = base_premium_per_household_yearly_krw(res["grade"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("위험도 점수 (0~100)", f"{res['score']}")
col2.metric("리스크 등급", res["grade_label"])
col3.metric("등급별 표준 요율(세대/년)", f"{std_prem:,.0f}원")
col4.metric("모형 연간 침해확률", f"{mc['breach_prob_used']*100:.1f}%")

tab_a, tab_b, tab_c = st.tabs(["언더라이팅·SHAP", "ALE·보험료(MC)", "등급·인수 가이드"])

with tab_a:
    c1, c2 = st.columns((1, 1))
    with c1:
        st.subheader("변수별 원시 기여(점수화 전)")
        st.dataframe(
            {k: round(v, 2) for k, v in res["contributions"].items()},
            use_container_width=True,
        )
        st.metric("조합·상호작용 추가 위험", f"{res['interaction']:.1f}점")
    with c2:
        st.subheader("SHAP 유사 변수 중요도(%)")
        fig_shap = px.bar(
            x=list(res["shap_percent"].values()),
            y=list(res["shap_percent"].keys()),
            orientation="h",
            labels={"x": "비중 (%)", "y": ""},
        )
        fig_shap.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_shap, width="stretch")

with tab_b:
    st.subheader("연간 손실 분포 (Monte Carlo)")
    s = mc["series"]
    fig_hist = px.histogram(
        s / 1_000_000,
        nbins=60,
        labels={"value": "연간 손실 (백만원)"},
    )
    fig_hist.update_layout(showlegend=False)
    st.plotly_chart(fig_hist, width="stretch")

    c3, c4, c5 = st.columns(3)
    c3.metric("ALE (기대손실 평균)", f"{mc['ale_mean']/1_000_000:,.2f}백만원/년")
    c4.metric("90% 구간 (5%~95%)", f"{mc['ci_low_90']/1_000_000:,.1f} ~ {mc['ci_high_90']/1_000_000:,.1f}백만원")
    c5.metric("PML (99분위)", f"{mc['pml_99']/1_000_000:,.1f}백만원")

    st.subheader("순보험료 역산 (ALE ÷ 목표손해율 × 팩터)")
    st.write(
        f"단지 연 순보험료: **{prem_ale['pure_premium_complex_yearly']/1_000_000:,.2f}백만원/년**, "
        f"세대당 **{prem_ale['pure_premium_per_household_yearly']:,.0f}원/년** "
        f"(월 **{prem_ale['pure_premium_per_household_monthly']:,.0f}원/세대**)"
    )

    # 간단 퍼센타일 곡선
    qs = [0.5, 0.75, 0.9, 0.95, 0.99]
    vals = [float(s.quantile(q)) / 1_000_000 for q in qs]
    fig_line = go.Figure(
        data=go.Scatter(x=[f"P{int(q*100)}" for q in qs], y=vals, mode="lines+markers")
    )
    fig_line.update_layout(
        title="손실 분포 퍼센타일 (백만원)",
        xaxis_title="",
        yaxis_title="백만원",
        height=320,
    )
    st.plotly_chart(fig_line, width="stretch")

with tab_c:
    st.markdown(
        """
| 위험도 점수 | 등급 | 표준 보험료 (3등급 30만원 기준) |
|------------|------|----------------------------------|
| 0~20 | 1등급 | 기준가 −20% |
| 21~40 | 2등급 | 기준가 −10% |
| 41~60 | 3등급 | 기준가 (약 30만원/세대/년) |
| 61~80 | 4등급 | 기준가 +30% |
| 81~100 | 5등급 | 기준가 +40% |
"""
    )
    st.info(
        "XGBoost·Isolation Forest·FAIR·지급심사 AI는 실데이터·학습 파이프라인이 필요합니다. "
        "본 앱은 동일 입력 재현 가능한 **투명한 근사 모형**으로 등급·요율·ALE를 동시에 점검합니다."
    )

st.divider()
st.caption("데이터 출처 예시: K-apt 공개정보, KISA 인증·통계, CVE 매핑 등은 문서 PHASE 1에 정리된 관측 설계를 참고하세요.")
