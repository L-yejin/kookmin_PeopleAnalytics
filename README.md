# 생성형 AI 업무도구 라이선스 배분 시뮬레이터

AI기반 People Analytics 기말 개인프로젝트(국민대학교 경영대학원)의 보조 산출물입니다.
가상 기업 A사가 2026년에 생성형 AI 업무도구를 시범 도입한 결과를 분석하고, 2027년 라이선스를 누구에게 먼저 배분할지 비교합니다.

- **시뮬레이터 실행:** `https://l-yejin.github.io/kookmin_PeopleAnalytics/`
- **데이터 고지:** 분석 데이터는 연구자가 생성한 **가상데이터**입니다. 실데이터는 이직률 기준값(고용노동부 「사업체노동력조사」 2023, 금융·보험업 300인 이상 상용근로자 연간 자발적 이직률 10.8%)에만 사용했습니다.

## 시뮬레이터로 보는 것
좌석 수, 배분 규칙(직급 순·무작위·효과 기반·효과 기반+연령 보정), 연령대 최소 비율, 첫해 학습 기간, 좌석당 비용·건당 가치를 바꾸면 다음이 즉시 계산됩니다.
1. 연간 추가 처리량과 신뢰구간 범위, 직급 순 대비 증가율
2. 투자 대비 효과(순효과·ROI·손익분기 건당 가치)
3. 집단별 배정 현황
4. 배분 대상의 구성(근속 3년 이하·45세 이상·여성·정형 직무 비율)

## 폴더 구성
| 경로 | 내용 |
|---|---|
| `index.html` | 라이선스 배분 시뮬레이터(웹 페이지) |
| `generate_v2.py` | 가상데이터 생성(seed 2026, 재실행 시 동일) |
| `derive_turnover_rate.py` | KOSIS 원자료에서 이직률 기준값 산출 |
| `validate_v2.py` | 가상데이터 점검·효과 회복 검증 |
| `analysis.py`, `alloc2.py`, `extra_checks.py` | 본 분석(DiD·집단별 효과·SEM·Cox·민감도), 배분 시뮬레이션, 잔차·교차검증 점검 |
| `params_table.md` | 가상데이터 생성 규칙표 |
| `turnover_benchmark.csv` | 산업·규모별 연간 자발적 이직률 산출 결과 |
| `data/` | 분석용 가상데이터(분기 패널, 직원·설문) |
| `truth/` | 실제 효과값 등 검증 전용 데이터(분석에는 사용하지 않음) |
| `out/` | 분석 결과(`results.json`), 그림, 표 |

## 실행 방법
```bash
pip install numpy pandas statsmodels semopy lifelines scikit-learn matplotlib scipy
python generate_v2.py      # 가상데이터 생성
python validate_v2.py      # 데이터 점검
python analysis.py         # 본 분석 -> out/results.json, out/fig, out/tables
python alloc2.py           # 배분 시뮬레이션
python extra_checks.py     # 잔차·교차검증 점검
```
`derive_turnover_rate.py`는 KOSIS에서 내려받은 「사업체노동력조사」 산업/규모별 고용 통계표(DT_118N_MON056, 2022.12~2023.12)를 `data/`에 넣은 뒤 실행합니다. 원자료는 용량 때문에 저장소에 포함하지 않았습니다.

## 출처
- 고용노동부. 사업체노동력조사: 산업/규모별 고용(DT_118N_MON056). KOSIS 국가통계포털. https://kosis.kr/statHtml/statHtml.do?orgId=118&tblId=DT_118N_MON056
- 이론·선행연구의 전체 참고문헌은 기말 보고서를 참고하세요.
