# NYC Taxi Trip Duration Prediction

택시 플랫폼의 소요시간 예측 모델 개발 

> 세부 EDA 과정, 통계 검정 결과, 피처 엔지니어링 로직 등 상세 내용은 [상세 분석 보기](docs/DETAILED_ANALYSIS.md) 참고

\---

## 핵심 결과

|모델|RMSE|RMSE (분)|MAPE|
|-|-|-|-|
|Stacking (RF + LGB + XGB + ET)|295.96초|4.93분|24.02%|
|TabNet|300.19초|5.00분|24.47%|

* MAPE 약 24%, RMSE 약 5분 수준의 소요시간
* 스태킹 모델이 TabNet 대비 미세하게 우수했으나, 두 모델 간 차이는 사실상 무의미한 수준
* 장거리 구간에서 타깃의 이분산성 확인 — 외부 변수(교통 혼잡도, 날씨) 부재로 인한 구조적 한계로 해석

## 사용 데이터

**NYC Taxi Trip Duration** (뉴욕 택시 소요시간 예측 데이터, 타겟변수: trip\_duration)
관측 기간: 2016-01 \~ 2016-06

- 링크: 'https://www.kaggle.com/competitions/nyc-taxi-trip-duration'

## 사용 도구

PostgreSQL, Python, Google Colab (딥러닝용)

## 오리지널 피처

`vendor\\\_id`(벤더 ID), `pickup\\\_datetime`(픽업 일시), `dropoff\\\_datetime`(하차 일시), `passenger\\\_count`(승객 수), `pickup\\\_longitude/latitude`(픽업 좌표), `dropoff\\\_longitude/latitude`(하차 좌표), `store\\\_and\\\_fwd\\\_flag`(데이터 저장 방식 플래그), `trip\\\_duration`(소요 시간, 타겟변수)

## 분석 흐름

1. 데이터 품질 확인
2. clean 테이블 형성 (전처리 포함)
3. EDA (범주형 변수와 타겟 변수의 관계 확인, 범주형 변수 간 교호작용 관찰 등)
4. 파생변수 추가 (일부 피처 생성에 군집 모델 적용)
5. 파생변수 추가 EDA
6. 피처 간 다중공선성 및 타겟변수와의 상관관계 확인
7. 모델링 전 추가 이상치 처리
8. 예측 중요변수와 SHAP 기준 중요변수 비교
9. 스태킹 estimator들의 개별 과적합 확인
10. 스태킹 적용 및 사후분석
11. 스태킹 모델 평가 지표 (RMSE, MAPE) 결과 확인
12. 딥러닝 TabNet 모델 형성
13. TabNet 과적합 확인
14. TabNet 평가 지표 (RMSE, MAPE) 결과 확인 및 스태킹 모델과 비교

## 모델링 요약

* **스태킹**: Random Forest, LightGBM, XGBoost, ExtraTrees를 base estimator로 사용. 내부 KFold로 OOF 예측값 생성 후 meta-learner에 전달하는 구조 (한계점: 별도의 다중공선성 확인이 및 과적합 확인이 없어, 이미 커진 차원으로인한 노이즈 학습이 의심됨)
* **딥러닝 (TabNet)**: n\_steps=3, gamma=1.3, Adam 옵티마이저 + StepLR 스케줄러, Early Stopping(patience=10) 적용. Best epoch 97에서 Train/Val RMSE gap -0.0012로 과적합 없음
* 다중공선성이 심한 변수(VIF 100만 초과)가 있어 트리 기반 모델을 주력 estimator로 선택
* 하버사인 거리가 타겟변수와 0.77의 강한 양의 상관관계를 보여 SHAP 중요도 1위 기록

## 프로젝트 구조

```
nyc-taxi-trip-duration/
├── README.md
├── requirements.txt

├── .gitignore
├── docs/
│   └── DETAILED\\\_ANALYSIS.md      # 상세 EDA, 통계 검정, 피처 엔지니어링
├── sql/
├── notebooks/
```

