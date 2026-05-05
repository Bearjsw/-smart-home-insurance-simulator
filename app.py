# -*- coding: utf-8 -*-
"""스마트홈·IoT 단지 보안보험 — 리스크 평가 및 보험료 시뮬레이터 (Streamlit).

실행: pip install -r requirements.txt 후
     streamlit run app.py
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="단지 스마트홈 보안보험 시뮬레이터", layout="wide")

try:
    from engine import (
        RiskInput,
        fair_attack_probability,
        load_trained_model,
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

st.markdown('<h1 class="app-title">아파트 단지 스마트홈·IoT 보안·개인정보 리스크 시뮬레이터</h1>', unsafe_allow_html=True)
st.caption(
    "리스크관리대회 자료의 PHASE(데이터·AI·보험료·지급) 구조를 반영한 출시 전 언더라이팅·요율 검증용 도구입니다. "
    "실제 사업용 모델이 아니라 의사결정·발표용 시뮬레이션입니다."
)
st.markdown(
    """
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 1.2rem;}
    html, body, [class*="css"]  {font-size: 14px;}
    h1 {font-size: 1.72rem !important; line-height: 1.25 !important;}
    .app-title {
        margin: 0.1rem 0 0.4rem 0.35rem !important;
        padding-left: 0.35rem;
        overflow: visible !important;
        white-space: normal !important;
        text-wrap: balance;
    }
    h2, h3 {line-height: 1.3 !important;}
    .stMetric {
        background: linear-gradient(180deg, rgba(59,130,246,0.08) 0%, rgba(37,99,235,0.03) 100%);
        border: 1px solid rgba(148,163,184,0.25);
        border-radius: 12px;
        padding: 0.6rem 0.8rem;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.88rem !important;
        white-space: normal !important;
        overflow-wrap: anywhere;
        word-break: keep-all;
        line-height: 1.2;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
    }
    [data-testid="stMetric"] {
        min-height: 112px;
    }
    [data-testid="stSidebar"] label p,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stCaption {
        font-size: 0.86rem !important;
        line-height: 1.25;
        white-space: normal !important;
        overflow-wrap: anywhere;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        white-space: normal !important;
        text-overflow: clip !important;
        overflow: visible !important;
        line-height: 1.2 !important;
    }
    .section-card {
        border: 1px solid rgba(148,163,184,0.25);
        border-radius: 14px;
        padding: 0.8rem 1rem;
        background: rgba(15,23,42,0.02);
        margin-bottom: 0.8rem;
    }
    .sidebar-card {
        border: 1px solid rgba(148,163,184,0.30);
        border-radius: 12px;
        padding: 0.7rem 0.8rem;
        background: rgba(30,41,59,0.04);
        margin: 0.2rem 0 0.8rem 0;
    }
    button[data-baseweb="tab"] p {
        font-size: 0.92rem !important;
        white-space: normal !important;
        overflow-wrap: anywhere;
        text-overflow: clip !important;
    }
    [data-testid="stDataFrame"] * {
        white-space: normal !important;
        text-overflow: clip !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

PLOTLY_PALETTE = ["#2563EB", "#14B8A6", "#8B5CF6", "#F59E0B", "#EF4444"]


@st.cache_data
def load_kapt_base(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


with st.sidebar:
    st.markdown('<div class="sidebar-card"><b>1. 단지 입력 (최종 로직)</b><br><span style="font-size:0.86rem;">기본 위험 변수 입력</span></div>', unsafe_allow_html=True)
    base_path = Path(__file__).resolve().parent / "data" / "kapt_base_20260501.csv"
    selected_complex: pd.Series | None = None

    if base_path.exists():
        base_df = load_kapt_base(str(base_path))
        labels = (
            base_df["sido"].astype(str)
            + " "
            + base_df["sigungu"].astype(str)
            + " | "
            + base_df["apt_name"].astype(str)
            + " ("
            + base_df["apt_code"].astype(str)
            + ")"
        )
        options = ["직접 입력"] + labels.tolist()
        selected_label = st.selectbox("K-apt 단지 선택 (자동입력)", options=options, index=0)
        if selected_label != "직접 입력":
            selected_complex = base_df.iloc[options.index(selected_label) - 1]
            st.caption("선택 단지 기준으로 세대수·준공연도·홈네트워크를 자동 반영했습니다.")

    default_households = int(selected_complex["households"]) if selected_complex is not None else 600
    default_completion_year = int(selected_complex["completion_year"]) if selected_complex is not None else 2014
    default_home_network = (
        str(selected_complex["home_network"])
        if selected_complex is not None and str(selected_complex["home_network"]) in {"있음", "없음"}
        else "있음"
    )

    net = st.selectbox("망 분리 여부", ["완전", "부분", "미이행"], index=2)
    incidents = st.number_input("과거 사고 이력 (건)", min_value=0, max_value=500, value=1)
    kisa = st.selectbox("KISA 인증(월패드·게이트웨이 등)", ["미취득", "취득"])
    home_network = st.selectbox(
        "홈네트워크 유무",
        ["있음", "없음"],
        index=0 if default_home_network == "있음" else 1,
    )
    cve_score = st.slider("CVE 점수 (0~10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    households = st.number_input("세대 수", min_value=1, max_value=50000, value=default_households)
    completion_year = st.number_input(
        "준공연도 (인프라 노후도 산정)",
        min_value=1970,
        max_value=datetime.now().year + 1,
        value=default_completion_year,
    )
    st.caption("준공연도는 인프라 노후도 변수로 사용됩니다.")

    st.markdown('<div class="sidebar-card"><b>2. 보험료 할인·할증 팩터 (PHASE 3)</b><br><span style="font-size:0.86rem;">해당 시 체크 (문서의 AI 실시간 갱신 팩터 예시)</span></div>', unsafe_allow_html=True)
    f_kisa100 = st.checkbox("KISA 인증 기기 비율 100%에 근접", value=False)
    f_infra_improved = st.checkbox("인프라 노후도 개선 조치(교체·리모델링) 완료", value=False)
    f_mssp = st.checkbox("보안 전문 업체 관리 계약", value=False)
    f_past = st.checkbox("과거 단지 단위 사고 이력(중대)", value=False)
    f_iot = st.checkbox("세대당 IoT 기기 50대 이상 다수", value=False)

    st.markdown('<div class="sidebar-card"><b>3. 시뮬레이션 설정</b><br><span style="font-size:0.86rem;">반복 횟수와 목표 손해율 설정</span></div>', unsafe_allow_html=True)
    n_mc = st.number_input("Monte Carlo 반복 수", min_value=2000, max_value=50000, value=10000, step=1000)
    target_lr = st.slider("목표 손해율", min_value=0.35, max_value=0.85, value=0.60)

    st.markdown('<div class="sidebar-card"><b>4. 매년 갱신 설정</b><br><span style="font-size:0.86rem;">경험요율 + 신뢰도 이론 반영</span></div>', unsafe_allow_html=True)
    apply_renewal = st.checkbox("매년 갱신 보험료 반영", value=True)
    years_operated = st.number_input("운영 연수(년)", min_value=0, max_value=50, value=3, step=1)
    last_year_claim_count = st.number_input("전년도 사고 건수", min_value=0, max_value=20, value=0, step=1)
    portfolio_ale_million = st.number_input(
        "전체 평균 ALE (백만원/년)",
        min_value=1.0,
        max_value=50000.0,
        value=3000.0,
        step=100.0,
    )
    credibility_k = st.number_input("신뢰도 K 계수", min_value=1, max_value=30, value=7, step=1)

inp = RiskInput(
    net,
    int(incidents),
    kisa,
    int(households),
    int(completion_year),
    float(cve_score),
    home_network,
)
errs = validate_input(inp)
if errs:
    st.error(" / ".join(errs))
    st.stop()

res = risk_score(inp, use_ml=True)
fair = fair_attack_probability(inp, float(res["score"]))
discounts: list[float] = []
if f_kisa100:
    discounts.append(-0.15)
if f_infra_improved:
    discounts.append(-0.10)
if f_mssp:
    discounts.append(-0.10)
if datetime.now().year - int(completion_year) >= 10:
    discounts.append(0.20)
if f_past:
    discounts.append(0.30)
if f_iot:
    discounts.append(0.15)

mc = monte_carlo_annual_loss(
    res["score"],
    inp.households,
    breach_probability_override=fair["probability"],
    n_sims=int(n_mc),
    seed=42,
)
prem_ale = premium_from_ale(
    mc["ale_mean"],
    inp.households,
    target_loss_ratio=target_lr,
    discount_factors=discounts,
)

# 매년 갱신: 경험요율 + 신뢰도 이론
claim_adj = 0.35 if int(last_year_claim_count) >= 2 else (0.20 if int(last_year_claim_count) == 1 else -0.10)
z = float(years_operated) / float(years_operated + credibility_k)
portfolio_ale = float(portfolio_ale_million) * 1_000_000.0
renewal_ale = z * float(mc["ale_mean"]) + (1.0 - z) * portfolio_ale
renewal_prem = premium_from_ale(
    renewal_ale,
    inp.households,
    target_loss_ratio=target_lr,
    discount_factors=discounts,
)
renewal_prem_yearly = float(renewal_prem["pure_premium_complex_yearly"]) * (1.0 + claim_adj)
renewal_per_h_year = renewal_prem_yearly / max(1, int(inp.households))
renewal_per_h_month = renewal_per_h_year / 12.0
col1, col2, col3, col4 = st.columns(4)
col1.metric("취약점 점수 (0~100)", f"{res['score']}")
col2.metric("리스크 등급", res["grade_label"])
col3.metric("인수 판단", res["underwriting_decision"])
col4.metric("연간 침해확률 (FAIR)", f"{mc['breach_prob_used']*100:.2f}%")

c_tef, c_cs = st.columns(2)
c_tef.metric("TEF", f"{fair['tef']:.4f}")
c_cs.metric("CS", f"{fair['cs']:.2f}")

if res["score_source"] == "ml":
    conf_txt = (
        f", 신뢰도 {res['ml_confidence']*100:.1f}%"
        if res.get("ml_confidence") is not None
        else ""
    )
    st.success(
        f"학습 모델 추론 사용 중 (학습 건수: {res.get('ml_train_rows', 'N/A')}{conf_txt})"
    )
else:
    if load_trained_model() is None:
        st.info("학습 모델이 없어 규칙 기반 점수를 사용 중입니다. `python train_model.py`로 모델을 생성하세요.")

tab_a, tab_b, tab_c = st.tabs(["취약점·SHAP", "ALE·보험료(MC)", "등급·인수 가이드"])

with tab_a:
    st.markdown('<div class="section-card">입력 변수별 기여도와 중요도를 한 눈에 확인합니다.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns((1, 1))
    with c1:
        st.subheader("변수별 원시 기여(점수화 전)")
        st.dataframe(
            {k: round(v, 2) for k, v in res["contributions"].items()},
            use_container_width=True,
        )
        st.metric("규칙 기반 합산 점수", f"{res['score']:.1f}점")
    with c2:
        st.subheader("SHAP 유사 변수 중요도(%)")
        fig_shap = px.bar(
            x=list(res["shap_percent"].values()),
            y=list(res["shap_percent"].keys()),
            orientation="h",
            labels={"x": "비중 (%)", "y": ""},
            color_discrete_sequence=PLOTLY_PALETTE,
        )
        fig_shap.update_traces(marker_color=PLOTLY_PALETTE[0])
        fig_shap.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_shap, width="stretch")

with tab_b:
    st.markdown('<div class="section-card">Monte Carlo 결과로 손실 분포와 순보험료를 확인합니다.</div>', unsafe_allow_html=True)
    st.subheader("연간 손실 분포 (Monte Carlo)")
    s = mc["series"]
    show_nonzero_only = st.toggle("침해 발생 케이스만 보기 (0 손실 제외)", value=True)
    use_log_y = st.toggle("Y축 로그 스케일", value=False)
    hist_data = s[s > 0] if show_nonzero_only else s
    if hist_data.empty:
        hist_data = s
    fig_hist = px.histogram(
        hist_data / 1_000_000,
        nbins=60,
        labels={"value": "연간 손실 (백만원)"},
        color_discrete_sequence=PLOTLY_PALETTE,
    )
    fig_hist.update_traces(marker_color=PLOTLY_PALETTE[1], opacity=0.85)
    fig_hist.update_layout(showlegend=False, yaxis_type="log" if use_log_y else "linear")
    st.plotly_chart(fig_hist, width="stretch")

    c3, c4, c5 = st.columns(3)
    c3.metric("ALE (기대손실 평균)", f"{mc['ale_mean']/1_000_000:,.2f}백만원/년")
    c4.metric("90% 구간 (5%~95%)", f"{mc['ci_low_90']/1_000_000:,.1f} ~ {mc['ci_high_90']/1_000_000:,.1f}백만원")
    c5.metric("PML (99분위)", f"{mc['pml_99']/1_000_000:,.1f}백만원")

    st.subheader("순보험료 역산 (ALE ÷ 목표손해율 × 팩터)")
    if apply_renewal:
        st.write(
            f"최초 가입 기준 순보험료: **{prem_ale['pure_premium_complex_yearly']/1_000_000:,.2f}백만원/년**\n\n"
            f"매년 갱신 반영 보험료: **{renewal_prem_yearly/1_000_000:,.2f}백만원/년**, "
            f"세대당 **{renewal_per_h_year:,.0f}원/년** (월 **{renewal_per_h_month:,.0f}원/세대**)"
        )
        st.caption(
            f"갱신 산식: Z={z:.2f}, 전년도 사고건수 조정률={claim_adj*100:+.0f}%, "
            f"갱신 ALE={renewal_ale/1_000_000:,.1f}백만원/년"
        )
    else:
        st.write(
            f"단지 연 순보험료: **{prem_ale['pure_premium_complex_yearly']/1_000_000:,.2f}백만원/년**, "
            f"세대당 **{prem_ale['pure_premium_per_household_yearly']:,.0f}원/년** "
            f"(월 **{prem_ale['pure_premium_per_household_monthly']:,.0f}원/세대**)"
        )

    # 간단 퍼센타일 곡선
    qs = [0.5, 0.75, 0.9, 0.95, 0.99]
    vals = [float(s.quantile(q)) / 1_000_000 for q in qs]
    fig_line = go.Figure(
        data=go.Scatter(
            x=[f"P{int(q*100)}" for q in qs],
            y=vals,
            mode="lines+markers",
            line=dict(color=PLOTLY_PALETTE[2], width=3),
            marker=dict(color=PLOTLY_PALETTE[3], size=8),
        )
    )
    fig_line.update_layout(
        title="손실 분포 퍼센타일 (백만원)",
        xaxis_title="",
        yaxis_title="백만원",
        height=320,
    )
    st.plotly_chart(fig_line, width="stretch")

with tab_c:
    st.markdown('<div class="section-card">등급은 보험료가 아니라 인수 정책 판단에 사용됩니다.</div>', unsafe_allow_html=True)
    st.markdown(
        """
| 등급 | 인수 여부 |
|------|-----------|
| 1~2등급 | 자동 인수 |
| 3등급 | 조건부 인수 (보안 조치 요구) |
| 4~5등급 | 거절 또는 고위험 특별 요율 |
"""
    )
    st.info(
        "최종 로직 기준: 등급은 인수 여부 판단에 사용하며, 보험료는 ALE 기반으로만 산정합니다."
    )

st.divider()
st.caption("데이터 출처 예시: K-apt 공개정보, KISA 인증·통계, CVE 매핑 등은 문서 PHASE 1에 정리된 관측 설계를 참고하세요.")
