# 단지별 라벨 데이터 + 학습 파이프라인

## 1) 라벨 데이터 준비

- 파일명: `data/complex_labels.csv`
- 템플릿: `data/complex_labels_template.csv`
- 필수 컬럼:
  - `network_separation` (`완전`/`부분`/`미이행`)
  - `incident_count` (0 이상 정수)
  - `kisa_cert` (`취득`/`미취득`)
  - `households` (1 이상 정수)
  - `completion_year` (연도)
  - `cve_score` (0~10 실수)
  - `home_network` (`있음`/`없음`)
  - `risk_grade_label` (1~5 정수, 학습 타깃)

## 2) 모델 학습

```bash
python train_model.py
```

성공 시 `models/risk_model.pkl` 생성.

## 3) 앱 추론 연동

- 앱 실행 시 `models/risk_model.pkl`이 있으면 자동으로 ML 추론을 사용.
- 모델이 없으면 기존 규칙 기반 점수로 자동 fallback.

## 4) 권장

- 최소 50행 이상 라벨 데이터 권장 (1000행 이상 추천)
- 등급 불균형이 심하면 `risk_grade_label` 분포를 균형화
