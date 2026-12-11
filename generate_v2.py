"""
기말 개인프로젝트 가상데이터 생성 코드 v2  (연구자 생성 가상데이터, 실데이터 아님)
주제: 생성형 AI 업무도구 도입 효과와 라이선스 배분 전략 (가상 기업 A사, 금융·IT서비스 사무직)

v2 변경점 (중간 피드백 반영)
 1) 모든 분포·효과크기·경로계수를 PARAMS 한 곳에 수치로 확정 -> params_table.md 자동 생성
 2) 부서 단위 도입(16개 부서) + 도입 부서 내 라이선스 추첨(60%)
    -> 부서 간 비교(DiD, ITT)와 부서 내 무작위 비교를 모두 가능하게 해 개인·집단 효과 차이 추정의 근거 확보
 3) JD-R 이중경로 구조(직무자원·직무요구 -> 몰입·소진 -> 이직의도 -> 실제 이직)와 설문 문항(2시점) 생성 -> SEM
 4) 직무유형(정형/비정형)별 효과 차이: 과업-기술 적합(TTF) 논리 반영
 5) 설문 무응답, 성별·연령대(공정성 점검용) 추가
 6) 효과 0 시나리오(null) 별도 생성 -> 거짓 양성 점검용

실행: python generate_v2.py   (seed 고정, 재실행 시 동일)
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent
SEED = 2026

PARAMS = {
    # ---------------- 조직 구조 ----------------
    "N_EMP": 1200, "N_DEPT": 40, "N_ROUTINE_DEPT": 20, "N_TREAT_DEPT": 16,
    "DEPT_SELECTION_STRENGTH": 1.0,        # 부서 평균 역량(z) 1SD 높을 때 선정 가중치 e^1.0배 (선택편의)
    "LICENSE_LOTTERY_P": 0.60,             # 도입 부서 내 라이선스 추첨 당첨 확률
    "GRADE_P": {"사원": 0.28, "대리": 0.30, "과장": 0.16, "차장": 0.14, "부장": 0.12},
    "GRADE_TENURE_MEAN": {"사원": 1.5, "대리": 4.5, "과장": 8.5, "차장": 13, "부장": 18},
    "TENURE_SD": 1.8, "FEMALE_P": 0.48,
    "PERF_SHARE": {"S": 0.10, "A": 0.25, "B": 0.40, "C": 0.20, "D": 0.05},
    # ---------------- 생산성(분기 처리량) ----------------
    "BASE_THROUGHPUT": {"정형": 130, "비정형": 90},   # 1인당 분기 처리 건수 기준값
    "ABILITY_ON_LOG_THR": 0.15, "DEPT_EFFECT_SD": 0.08, "QUARTER_TREND": 0.01, "THR_NOISE_SD": 0.08,
    "TAU_BASE": {"정형": 0.12, "비정형": 0.06},       # 라이선스 효과(로그 포인트): 정형 약 13%, 비정형 약 6%
    "TAU_LOW_TENURE": 0.05,                          # 근속 3년 이하 추가 효과
    "TAU_LOW_PERF": 0.04,                            # 사전 성과 C·D 추가 효과
    "TAU_HIGH_PERF": -0.03,                          # 사전 성과 S·A 감소분
    "RAMP_FIRST_QUARTER": 0.6,                       # 도입 첫 분기는 효과의 60%(학습 기간)
    "REWORK_BASE": 0.08, "REWORK_CHANGE": {"정형": -0.10, "비정형": 0.00, "비정형_고성과": 0.05},
    # ---------------- 설문 잠재변수 구조 (JD-R) ----------------
    "A_JR": {"정형": 0.45, "비정형": 0.30},          # 라이선스 -> 직무자원
    "A_JD": 0.20, "A_JD_AGE45": 0.15,               # 라이선스 -> 직무요구(학습부담·대체불안), 45세 이상 추가
    "STABILITY": 0.50,                              # 사전 -> 사후 안정성 계수
    "B_ENG_JR": 0.40, "B_ENG_JD": -0.15,
    "B_BUR_JD": 0.40, "B_BUR_JR": -0.20,
    "B_TI_ENG": -0.35, "B_TI_BUR": 0.30, "B_TI_TENURE": -0.15,
    "LATENT_NOISE_SD": 0.70,
    "ITEM_LOADINGS": [0.85, 0.80, 0.75], "ITEM_NOISE_SD": 0.50,
    "POST_NONRESPONSE": 0.10, "POST_NONRESPONSE_HIGH_TI": 0.05,
    # ---------------- 이직 ----------------
    "ANNUAL_VOLUNTARY_TURNOVER": 0.108,  # 사업체노동력조사 2023, 금융·보험업 300인 이상 상용 자발적 이직률(derive_turnover_rate.py), 민감도 9.3%·11.4%
    "HAZARD_TI": 0.55, "HAZARD_TENURE": -0.25,
}

GRADES = list(PARAMS["GRADE_P"])
PERF = list(PARAMS["PERF_SHARE"])
QUARTERS = [f"{y}Q{q}" for y in (2025, 2026) for q in (1, 2, 3, 4)]
T_INDEX = list(range(-4, 4))
ITEMS = {
    "jr": ["업무 수행에 필요한 지원을 충분히 받는다", "업무 방식을 스스로 결정할 수 있다", "반복 업무에 쓰는 시간이 적다"],
    "jd": ["새로운 도구·방법을 익히는 부담이 크다", "내 업무가 기술로 대체될까 걱정된다", "업무 속도에 대한 압박이 크다"],
    "eng": ["일할 때 활력이 있다", "내 일에 의미와 열의를 느낀다", "일할 때 시간 가는 줄 모른다"],
    "bur": ["일 때문에 정신적으로 지쳐 있다", "퇴근할 때 완전히 소진된 느낌이다", "일에 대한 흥미가 줄었다"],
    "ti": ["내년에 이직을 진지하게 고려할 것이다", "다른 회사 채용 공고를 자주 찾아본다", "기회가 되면 회사를 떠날 것이다"],
}
DEPT_NAMES = {"정형": ["여신심사", "정산", "고객지원", "계약관리", "준법점검"],
              "비정형": ["경영기획", "데이터분석", "상품기획", "마케팅", "IT개발"]}


def build_population(rng, P):
    n, nd = P["N_EMP"], P["N_DEPT"]
    sizes = rng.multinomial(n, np.ones(nd) / nd)
    jt = np.array(["정형"] * P["N_ROUTINE_DEPT"] + ["비정형"] * (nd - P["N_ROUTINE_DEPT"]))
    rng.shuffle(jt)
    cnt, names = {"정형": 0, "비정형": 0}, []
    for j in jt:
        names.append(f"{DEPT_NAMES[j][cnt[j] % 5]}{cnt[j] // 5 + 1}팀"); cnt[j] += 1
    dept = pd.DataFrame({"dept_id": [f"D{i+1:02d}" for i in range(nd)], "dept_name": names, "job_type": jt,
                         "dept_effect": rng.normal(0, P["DEPT_EFFECT_SD"], nd)})
    e = pd.DataFrame({"dept_id": np.repeat(dept.dept_id, sizes)}).reset_index(drop=True)
    e["emp_id"] = [f"E{i+1:04d}" for i in range(n)]
    e = e.merge(dept, on="dept_id")
    e["gender"] = np.where(rng.random(n) < P["FEMALE_P"], "여", "남")
    e["grade"] = rng.choice(GRADES, n, p=list(P["GRADE_P"].values()))
    e["grade_num"] = e.grade.map({g: i + 1 for i, g in enumerate(GRADES)})
    e["tenure_2025"] = np.clip(e.grade.map(P["GRADE_TENURE_MEAN"]) + rng.normal(0, P["TENURE_SD"], n), 0.25, 30).round(2)
    e["age_2025"] = np.clip(25 + e.tenure_2025 + rng.normal(2, 2.5, n), 23, 59).round().astype(int)
    e["age_group"] = pd.cut(e.age_2025, [0, 34, 44, 99], labels=["34세 이하", "35~44세", "45세 이상"]).astype(str)
    zt = (e.tenure_2025 - e.tenure_2025.mean()) / e.tenure_2025.std()
    e["z_tenure"] = zt
    e["ability"] = 0.25 * zt + 3 * e.dept_effect + rng.normal(0, 1, n)
    score = e.ability + rng.normal(0, 0.7, n)
    cuts = np.quantile(score, np.cumsum(list(P["PERF_SHARE"].values())[::-1])[:-1])   # D, C, B, A 경계
    e["pre_perf_grade"] = [PERF[4 - int((s > cuts).sum())] for s in score]
    # 부서 선정 (선택편의)
    dm = e.groupby("dept_id").ability.mean()
    w = np.exp(P["DEPT_SELECTION_STRENGTH"] * (dm - dm.mean()) / dm.std())
    treat = rng.choice(dm.index, P["N_TREAT_DEPT"], replace=False, p=w / w.sum())
    e["dept_treat"] = e.dept_id.isin(treat).astype(int)
    # 부서 내 라이선스 층화 추첨: 부서 × 근속(3년 이하/초과) 층마다 정확히 60%를 무작위 배정
    e["license"] = 0
    e["stratum"] = e.dept_id + "_" + (e.tenure_2025 <= 3).astype(str)
    for _, idx in e[e.dept_treat == 1].groupby("stratum").groups.items():
        idx = np.array(list(idx)); k = int(round(P["LICENSE_LOTTERY_P"] * len(idx)))
        e.loc[rng.choice(idx, k, replace=False), "license"] = 1
    e = e.drop(columns="stratum")
    return e


def latent_and_items(e, rng, P, null):
    n = len(e); s = P["LATENT_NOISE_SD"]; L = e.license.values
    eff = 0.0 if null else 1.0
    a_jr = np.where(e.job_type == "정형", P["A_JR"]["정형"], P["A_JR"]["비정형"]) * eff
    a_jd = (P["A_JD"] + P["A_JD_AGE45"] * (e.age_2025 >= 45)) * eff
    lat = {}
    lat["jr0"] = 0.2 * e.ability + rng.normal(0, s, n)
    lat["jd0"] = rng.normal(0, s, n)
    lat["eng0"] = P["B_ENG_JR"] * lat["jr0"] + P["B_ENG_JD"] * lat["jd0"] + 0.15 * e.ability + rng.normal(0, s, n)
    lat["bur0"] = P["B_BUR_JD"] * lat["jd0"] + P["B_BUR_JR"] * lat["jr0"] + rng.normal(0, s, n)
    lat["ti0"] = P["B_TI_ENG"] * lat["eng0"] + P["B_TI_BUR"] * lat["bur0"] + P["B_TI_TENURE"] * e.z_tenure + rng.normal(0, s, n)
    st = P["STABILITY"]
    lat["jr1"] = st * lat["jr0"] + a_jr * L + rng.normal(0, s, n)
    lat["jd1"] = st * lat["jd0"] + a_jd * L + rng.normal(0, s, n)
    lat["eng1"] = st * lat["eng0"] + P["B_ENG_JR"] * lat["jr1"] + P["B_ENG_JD"] * lat["jd1"] + rng.normal(0, s, n)
    lat["bur1"] = st * lat["bur0"] + P["B_BUR_JD"] * lat["jd1"] + P["B_BUR_JR"] * lat["jr1"] + rng.normal(0, s, n)
    lat["ti1"] = st * lat["ti0"] + P["B_TI_ENG"] * lat["eng1"] + P["B_TI_BUR"] * lat["bur1"] + P["B_TI_TENURE"] * e.z_tenure + rng.normal(0, s, n)
    lat = pd.DataFrame(lat)
    items = {}
    for wave in (0, 1):
        for c in ITEMS:
            for k, lam in enumerate(P["ITEM_LOADINGS"]):
                v = 3 + lam * lat[f"{c}{wave}"] + rng.normal(0, P["ITEM_NOISE_SD"], n)
                items[f"w{wave+1}_{c}{k+1}"] = np.clip(np.round(v), 1, 5).astype(int)
    return lat, pd.DataFrame(items), a_jr, a_jd


def simulate(e0, rng, P, null=False):
    e = e0.copy(); n = len(e)
    lat, items, a_jr, a_jd = latent_and_items(e, rng, P, null)
    eff = 0.0 if null else 1.0
    tau = (np.where(e.job_type == "정형", P["TAU_BASE"]["정형"], P["TAU_BASE"]["비정형"])
           + P["TAU_LOW_TENURE"] * (e.tenure_2025 <= 3) + P["TAU_LOW_PERF"] * e.pre_perf_grade.isin(["C", "D"])
           + P["TAU_HIGH_PERF"] * e.pre_perf_grade.isin(["S", "A"])) * eff
    rw = np.where(e.job_type == "정형", P["REWORK_CHANGE"]["정형"],
                  np.where(e.pre_perf_grade.isin(["S", "A"]), P["REWORK_CHANGE"]["비정형_고성과"], P["REWORK_CHANGE"]["비정형"])) * eff
    base = e.job_type.map(P["BASE_THROUGHPUT"]).values

    # 이직 위험: 분기 기저확률을 연간 목표치에 맞춤
    qh = 1 - (1 - P["ANNUAL_VOLUNTARY_TURNOVER"]) ** 0.25
    ti_sd = lat.ti0.std()
    rows, alive = [], np.ones(n, bool)
    exit_t = np.full(n, np.nan); exit_m = np.full(n, np.nan)
    for t, q in zip(T_INDEX, QUARTERS):
        post = int(t >= 0); ramp = P["RAMP_FIRST_QUARTER"] if t == 0 else 1.0
        tenure = e.tenure_2025 + (t + 4) / 4
        lic_on = e.license.values * post
        logy = (np.log(base) + P["ABILITY_ON_LOG_THR"] * e.ability + e.dept_effect + P["QUARTER_TREND"] * (t + 4)
                + rng.normal(0, P["THR_NOISE_SD"], n) + tau * lic_on * ramp)
        thr = np.exp(logy)
        rework = np.clip((P["REWORK_BASE"] - 0.012 * e.ability + rng.normal(0, 0.015, n)) * (1 + rw * lic_on), 0.005, 0.4)
        usage = np.where(lic_on == 1, rng.poisson(np.where(e.job_type == "정형", 8, 6) + 2 * (e.tenure_2025 <= 3)), 0)
        a = np.where(alive)[0]
        rows.append(pd.DataFrame({"emp_id": e.emp_id.values[a], "dept_id": e.dept_id.values[a], "dept_name": e.dept_name.values[a],
            "job_type": e.job_type.values[a], "gender": e.gender.values[a], "grade": e.grade.values[a],
            "tenure_years": np.round(tenure.values[a], 2), "age": e.age_2025.values[a] + post,
            "pre_perf_grade": e.pre_perf_grade.values[a], "quarter": q, "t": t, "dept_treat": e.dept_treat.values[a],
            "license": e.license.values[a], "post": post, "throughput": np.round(np.asarray(thr)[a]).astype(int),
            "rework_rate_pct": np.round(np.asarray(rework)[a] * 100, 2), "usage": usage[a]}))
        # 해당 분기의 이직의도: 도입 전 ti0, 도입 후 3분기에 걸쳐 ti1로 이동
        w = 0 if t < 0 else min(1.0, (t + 1) / 3)
        ti_t = ((1 - w) * lat.ti0 + w * lat.ti1) / ti_sd
        lin = P["HAZARD_TI"] * ti_t + P["HAZARD_TENURE"] * (np.log1p(tenure) - np.log1p(tenure).mean())
        lin = lin - np.log(np.mean(np.exp(lin)))          # 평균 위험을 기저확률에 맞춤
        p = 1 - (1 - qh) ** np.exp(lin)
        leave = alive & (rng.random(n) < p)
        exit_t[leave] = t; exit_m[leave] = (t + 4) * 3 + rng.integers(1, 4, leave.sum())
        alive &= ~leave

    panel = pd.concat(rows, ignore_index=True).rename(columns={"usage": "ai_usage_weekly"})
    # 설문: 1차(2025H2, t=-2) 재직자 전원 응답 가정, 2차(2026H2, t=2) 재직자 중 무응답 발생
    left_before_w1 = exit_t < -2
    left_before_w2 = exit_t < 2
    nonresp = rng.random(n) < (P["POST_NONRESPONSE"] + P["POST_NONRESPONSE_HIGH_TI"] * (lat.ti0 > lat.ti0.quantile(0.8)))
    w1cols = [c for c in items if c.startswith("w1_")]; w2cols = [c for c in items if c.startswith("w2_")]
    items.loc[left_before_w1, w1cols] = np.nan
    items.loc[left_before_w2 | nonresp, w2cols] = np.nan
    emp = e[["emp_id", "dept_id", "dept_name", "job_type", "gender", "age_2025", "age_group", "grade", "grade_num",
             "tenure_2025", "pre_perf_grade", "dept_treat", "license"]].copy()
    emp = pd.concat([emp, items.astype("Int64")], axis=1)
    emp["left_before_adoption"] = (exit_t < 0).astype(int)
    emp["event_12m"] = (exit_t >= 0).astype(int)
    emp["duration_months"] = np.where(exit_t >= 0, exit_m - 12, 12)
    emp.loc[emp.left_before_adoption == 1, ["event_12m", "duration_months"]] = np.nan
    truth = pd.concat([e[["emp_id", "dept_treat", "license", "job_type", "ability"]],
                       pd.DataFrame({"true_tau_log": tau, "true_tau_pct": np.expm1(tau), "true_rework_change": rw,
                                     "a_jr": a_jr, "a_jd": a_jd}), lat.round(4)], axis=1)
    return panel, emp, truth


def params_table(P):
    rows = [
        ("조직", "직원·부서", f"{P['N_EMP']}명, {P['N_DEPT']}개 부서(정형 {P['N_ROUTINE_DEPT']}, 비정형 {P['N_DEPT']-P['N_ROUTINE_DEPT']})", "가상 기업 설정"),
        ("조직", "도입 부서 선정", f"{P['N_TREAT_DEPT']}개, 부서 평균역량 1SD당 선정 가중치 e^{P['DEPT_SELECTION_STRENGTH']}", "현실의 선택편의 재현"),
        ("조직", "부서 내 라이선스 층화 추첨", f"부서×근속 층별 정확히 {P['LICENSE_LOTTERY_P']:.0%}", "한정 라이선스의 무작위 배정"),
        ("인적 특성", "직급 분포", ", ".join(f"{k} {v:.0%}" for k, v in P["GRADE_P"].items()), "7주차 수업 데이터 분포"),
        ("인적 특성", "근속(년)", "직급별 평균 " + ", ".join(f"{k} {v}" for k, v in P["GRADE_TENURE_MEAN"].items()) + f", SD {P['TENURE_SD']}", "가정값"),
        ("인적 특성", "사전 성과등급", ", ".join(f"{k} {v:.0%}" for k, v in P["PERF_SHARE"].items()), "상대평가 배분 관행"),
        ("생산성", "분기 처리량 기준", f"정형 {P['BASE_THROUGHPUT']['정형']}건, 비정형 {P['BASE_THROUGHPUT']['비정형']}건, 로그정규(잔차 SD {P['THR_NOISE_SD']}), 부서효과 SD {P['DEPT_EFFECT_SD']}", "가정값"),
        ("생산성", "라이선스 효과(로그)", f"정형 {P['TAU_BASE']['정형']}, 비정형 {P['TAU_BASE']['비정형']}; 근속≤3년 +{P['TAU_LOW_TENURE']}, C·D +{P['TAU_LOW_PERF']}, S·A {P['TAU_HIGH_PERF']}; 첫 분기 {P['RAMP_FIRST_QUARTER']:.0%}", "Brynjolfsson et al.(2025) 평균 약 15%·저숙련 효과 큼, Dell'Acqua et al. 과업 적합 범위 밖 효과 감소"),
        ("생산성", "재작업률", f"기준 {P['REWORK_BASE']:.0%}; 정형 {P['REWORK_CHANGE']['정형']:+.0%}, 비정형 고성과 {P['REWORK_CHANGE']['비정형_고성과']:+.0%} (상대 변화)", "고숙련자 품질 소폭 하락 보고(Brynjolfsson et al., 2025)"),
        ("JD-R 경로", "라이선스→직무자원", f"정형 {P['A_JR']['정형']}, 비정형 {P['A_JR']['비정형']}", "JD-R, TTF"),
        ("JD-R 경로", "라이선스→직무요구", f"{P['A_JD']} (+{P['A_JD_AGE45']} 45세 이상)", "학습부담·대체불안"),
        ("JD-R 경로", "직무자원·요구→몰입", f"{P['B_ENG_JR']}, {P['B_ENG_JD']}", "Bakker & Demerouti(2007)"),
        ("JD-R 경로", "직무요구·자원→소진", f"{P['B_BUR_JD']}, {P['B_BUR_JR']}", "Bakker & Demerouti(2007)"),
        ("JD-R 경로", "몰입·소진→이직의도", f"{P['B_TI_ENG']}, {P['B_TI_BUR']} (근속 {P['B_TI_TENURE']})", "Griffeth et al.(2000) 방향"),
        ("JD-R 경로", "사전→사후 안정성 / 잔차 SD", f"{P['STABILITY']} / {P['LATENT_NOISE_SD']}", "가정값"),
        ("설문", "문항", f"구성개념별 3문항, 5점 척도, 요인적재 {P['ITEM_LOADINGS']}, 문항 오차 SD {P['ITEM_NOISE_SD']}", "가상 문항(실제 척도 문항 아님)"),
        ("설문", "2차 무응답", f"{P['POST_NONRESPONSE']:.0%} (+{P['POST_NONRESPONSE_HIGH_TI']:.0%} 사전 이직의도 상위 20%)", "가정값"),
        ("이직", "연간 자발적 이직률", f"{P['ANNUAL_VOLUNTARY_TURNOVER']:.1%}; 위험: 이직의도 {P['HAZARD_TI']}/SD, 로그근속 {P['HAZARD_TENURE']}", "고용노동부 사업체노동력조사(2023) 금융·보험업 300인 이상 상용 자발적 이직률 10.8%; 민감도 9.3%(금융 전체)·11.4%(정보통신 300인 이상)"),
    ]
    md = ["| 구분 | 항목 | 설정값 | 근거 |", "|---|---|---|---|"] + [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return "\n".join(md)


def main():
    P = PARAMS
    (ROOT / "data").mkdir(exist_ok=True); (ROOT / "truth").mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    pop = build_population(rng, P)
    for tag, null in (("main", False), ("null", True)):
        panel, emp, truth = simulate(pop, np.random.default_rng(SEED + (1 if not null else 2)), P, null)
        out = ROOT / ("data" if tag == "main" else "truth")
        panel.to_csv(out / f"panel_quarterly{'' if tag=='main' else '_null'}.csv", index=False, encoding="utf-8-sig")
        emp.to_csv(out / f"employee_survey{'' if tag=='main' else '_null'}.csv", index=False, encoding="utf-8-sig")
        truth.to_csv(ROOT / "truth" / f"true_effects_{tag}.csv", index=False, encoding="utf-8-sig")
        print(f"[{tag}] panel {len(panel):,}행 / 직원 {len(emp):,}명")
    (ROOT / "truth" / "params.json").write_text(json.dumps(P, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "params_table.md").write_text("# 가상데이터 생성 규칙표 (연구자 생성 가상데이터)\n\n" + params_table(P) +
        "\n\n## 설문 문항 (가상)\n\n" + "\n".join(f"- {c}{k+1}: {t}" for c, ts in ITEMS.items() for k, t in enumerate(ts)), encoding="utf-8")


if __name__ == "__main__":
    main()
