"""
가상데이터 v2 점검 및 효과 회복 검증
 1) 기본 분포·이직률·사전 균형  2) 척도 신뢰도(Cronbach α)
 3) DiD: 부서 단위 ITT(단순비교 대비 편의 확인) / 도입 부서 내 추첨 비교
 4) 집단별 효과(직무유형×근속×사전성과) 추정 vs 실제값
 5) SEM(추첨 표본): JD-R 경로 회복 여부  6) Cox 이직 모형  7) null 시나리오 거짓 양성 점검
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, semopy, warnings
from lifelines import CoxPHFitter
from pathlib import Path
warnings.filterwarnings("ignore")
R = Path(__file__).parent
out = []
def p(*a): out.append(" ".join(str(x) for x in a))

def load(tag):
    sfx = "" if tag == "main" else "_null"; base = R / ("data" if tag == "main" else "truth")
    return (pd.read_csv(base / f"panel_quarterly{sfx}.csv"), pd.read_csv(base / f"employee_survey{sfx}.csv"),
            pd.read_csv(R / "truth" / f"true_effects_{tag}.csv"))

def did(panel, sample, var):
    d = panel[sample].copy(); d["ly"] = np.log(d.throughput); d["x"] = d[var] * d.post
    for _ in range(30):
        for g in ("emp_id", "t"):
            for c in ("ly", "x"): d[c] -= d.groupby(g)[c].transform("mean")
    m = smf.ols("ly ~ x - 1", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.dept_id)[0]})
    b, se = m.params.x, m.bse.x
    return np.expm1(b), np.expm1(b - 1.96 * se), np.expm1(b + 1.96 * se)

def alpha(df):
    df = df.dropna(); k = df.shape[1]
    return k / (k - 1) * (1 - df.var().sum() / df.sum(axis=1).var())

for tag in ("main", "null"):
    panel, emp, tr = load(tag)
    p(f"\n==================== [{tag}] ====================")
    if tag == "main":
        p("[1] 기본 분포")
        p(f"직원 {len(emp)}명, 부서 {emp.dept_id.nunique()}개, 도입 부서 {emp[emp.dept_treat==1].dept_id.nunique()}개, "
          f"도입 부서 직원 {emp.dept_treat.sum()}명 중 라이선스 {emp.license.sum()}명")
        p("직급: " + ", ".join(f"{k} {v:.0%}" for k, v in emp.grade.value_counts(normalize=True).items()))
        p("성과등급: " + ", ".join(f"{k} {v:.0%}" for k, v in emp.pre_perf_grade.value_counts(normalize=True).sort_index().items()))
        p(f"성별 여 {np.mean(emp.gender=='여'):.0%}, 연령대: " + ", ".join(f"{k} {v:.0%}" for k, v in emp.age_group.value_counts(normalize=True).sort_index().items()))
        p(f"2025년 연간 자발적 이직률(도입 전): {emp.left_before_adoption.mean():.1%}")
        pre = panel[panel.post == 0].groupby("emp_id").throughput.mean()
        e = emp.join(pre.rename("pre_thr"), on="emp_id")
        def smd(g, cols):
            b = e.groupby(g)[cols].mean().T; b["SMD"] = (b[1] - b[0]) / e[cols].std(); return b.round(3)
        p("\n사전 균형: 도입 부서 vs 미도입 부서 (|SMD|>0.1 불균형)"); p(smd("dept_treat", ["tenure_2025", "age_2025", "grade_num", "pre_thr"]).to_string())
        et = e[e.dept_treat == 1]
        b = et.groupby("license")[["tenure_2025", "age_2025", "grade_num", "pre_thr"]].mean().T
        b["SMD"] = (b[1] - b[0]) / et[["tenure_2025", "age_2025", "grade_num", "pre_thr"]].std()
        p("\n사전 균형: 도입 부서 내 당첨 vs 미당첨 (추첨이므로 균형 기대)"); p(b.round(3).to_string())
        p("\n[2] 척도 신뢰도 (Cronbach α)")
        for c in ("jr", "jd", "eng", "bur", "ti"):
            p(f"{c}: 1차 {alpha(emp[[f'w1_{c}{k}' for k in (1,2,3)]]):.2f} / 2차 {alpha(emp[[f'w2_{c}{k}' for k in (1,2,3)]]):.2f}")
        p(f"2차 설문 응답률(재직자 기준): {emp.loc[emp.event_12m.fillna(1)==0,'w2_ti1'].notna().mean():.0%}")

    p("\n[3] 처리량 효과 (실제값 vs 추정치, 95% CI)")
    post = panel[panel.post == 1]
    naive = post[post.license == 1].throughput.mean() / post[post.license == 0].throughput.mean() - 1
    true_lic = tr[tr.license == 1].true_tau_pct.mean()
    itt_true = tr[tr.dept_treat == 1].true_tau_pct.mean() * 0.6 / max(tr[tr.dept_treat == 1].license.mean(), 1e-9) * tr[tr.dept_treat == 1].license.mean() / 0.6
    p(f"실제 효과(라이선스 보유자 평균): {true_lic:.1%}")
    p(f"단순 비교(도입 후 보유자 vs 비보유자): {naive:.1%}  <- 선택편의 포함")
    est, lo, hi = did(panel, panel.index == panel.index, "dept_treat")
    p(f"부서 단위 DiD(ITT, 부서 군집 SE): {est:.1%} [{lo:.1%}, {hi:.1%}]  (라이선스율 약 60%를 반영한 실제 ITT ≈ {tr[tr.dept_treat==1].true_tau_pct.mean()*tr[tr.dept_treat==1].license.mean():.1%})")
    est, lo, hi = did(panel, panel.dept_treat == 1, "license")
    p(f"도입 부서 내 추첨 비교 DiD: {est:.1%} [{lo:.1%}, {hi:.1%}]")

    if tag == "main":
        p("\n[4] 집단별 효과 (도입 부서 내 추첨 표본, 집단별 DiD) vs 실제값")
        e2 = emp[["emp_id", "tenure_2025", "pre_perf_grade"]].copy()
        e2["grp"] = (emp.job_type + "·" + np.where(emp.tenure_2025 <= 3, "근속3년↓", "근속3년↑") + "·" +
                     np.select([emp.pre_perf_grade.isin(["S", "A"]), emp.pre_perf_grade.isin(["C", "D"])], ["고성과", "저성과"], "중간"))
        pp = panel.merge(e2[["emp_id", "grp"]], on="emp_id"); tt = tr.merge(e2[["emp_id", "grp"]], on="emp_id")
        rows = []
        for g, sub in pp[pp.dept_treat == 1].groupby("grp"):
            if sub.emp_id.nunique() < 25: continue
            est, lo, hi = did(sub, sub.index == sub.index, "license")
            rows.append((g, sub.emp_id.nunique(), tt[(tt.grp == g) & (tt.license == 1)].true_tau_pct.mean(), est, lo, hi))
        g = pd.DataFrame(rows, columns=["집단", "n", "실제", "추정", "하한", "상한"]).sort_values("추정", ascending=False)
        p(g.to_string(index=False, formatters={c: "{:.1%}".format for c in ["실제", "추정", "하한", "상한"]}))
        p(f"집단 순위 상관(실제 vs 추정): {g[['실제','추정']].corr(method='spearman').iloc[0,1]:.2f}")

        p("\n[5] SEM (도입 부서 내 추첨 표본, 2차 설문 응답자) - semopy")
        s = emp[(emp.dept_treat == 1)].dropna(subset=[c for c in emp if c.startswith("w2_")]).copy()
        for c in ("jr", "jd", "eng", "bur", "ti"):
            s[f"pre_{c}"] = s[[f"w1_{c}{k}" for k in (1, 2, 3)]].mean(axis=1)
        s = s.astype({c: float for c in s.columns if c.startswith(("w1_", "w2_"))})
        model = """
        JR =~ w2_jr1 + w2_jr2 + w2_jr3
        JD =~ w2_jd1 + w2_jd2 + w2_jd3
        ENG =~ w2_eng1 + w2_eng2 + w2_eng3
        BUR =~ w2_bur1 + w2_bur2 + w2_bur3
        TI =~ w2_ti1 + w2_ti2 + w2_ti3
        JR ~ license + pre_jr
        JD ~ license + pre_jd
        ENG ~ JR + JD + pre_eng
        BUR ~ JR + JD + pre_bur
        TI ~ ENG + BUR + pre_ti
        """
        m = semopy.Model(model); m.fit(s[[c for c in s if c.startswith(("w2_", "pre_"))] + ["license"]].assign(license=s.license.astype(float)))
        est = m.inspect(std_est=True)
        est = est[est.op == "~"][["lval", "rval", "Estimate", "Est. Std", "p-value"]]
        p(f"n={len(s)}"); p(est.round(3).to_string(index=False))
        st = semopy.calc_stats(m).T
        p("적합도: " + ", ".join(f"{k} {float(st.loc[k].iloc[0]):.3f}" for k in ["CFI", "TLI", "RMSEA"] if k in st.index))
        p("실제 설정 방향: 라이선스→JR(+), 라이선스→JD(+), JR→ENG(+), JD→ENG(-), JD→BUR(+), JR→BUR(-), ENG→TI(-), BUR→TI(+)")

    p("\n[6] Cox 비례위험 (도입 시점 재직자, 12개월)")
    c = emp[emp.left_before_adoption == 0].copy()
    c["routine"] = (c.job_type == "정형").astype(int)
    cph = CoxPHFitter().fit(c[["duration_months", "event_12m", "dept_treat", "license", "tenure_2025", "grade_num", "routine"]],
                            "duration_months", "event_12m", cluster_col=None)
    s = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(3)
    p(s.to_string())
    p(f"12개월 이직률: 미도입 {c[c.dept_treat==0].event_12m.mean():.1%} / 도입·미당첨 {c[(c.dept_treat==1)&(c.license==0)].event_12m.mean():.1%} / 당첨 {c[c.license==1].event_12m.mean():.1%}")

txt = "\n".join(out); print(txt)
(R / "validation_report_v2.txt").write_text(txt, encoding="utf-8")

# ---------------- [7] 몬테카를로 점검: 추첨 비교 추정량의 편의·검정력·거짓 양성 ----------------
import importlib.util
spec = importlib.util.spec_from_file_location("gen", R / "generate_v2.py"); gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
pop = gen.build_population(np.random.default_rng(gen.SEED), gen.PARAMS)
p("\n==================== [몬테카를로 200회] ====================")
p("도입 부서 내 추첨 비교: 개인별 (도입 후 평균 − 도입 전 평균) 로그처리량을 라이선스에 회귀, 부서 군집 SE")
for null in (True, False):
    est, rej, cov = [], 0, 0
    for r in range(200):
        panel, emp, tr = gen.simulate(pop, np.random.default_rng(10_000 + r), gen.PARAMS, null=null)
        q = panel[panel.dept_treat == 1].copy(); q["ly"] = np.log(q.throughput)
        g = q.groupby(["emp_id", "dept_id", "license", "post"]).ly.mean().unstack().dropna().reset_index()
        g["d"] = g[1] - g[0]
        m = smf.ols("d ~ license", g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.dept_id)[0]})
        b, se = m.params.license, m.bse.license
        truth = 0.0 if null else np.log1p(tr[tr.license == 1].true_tau_pct).mean() * 0.9   # 첫 분기 60% 반영한 도입 후 평균
        est.append(b); rej += abs(b / se) > 1.96; cov += (b - 1.96 * se <= truth <= b + 1.96 * se)
    p(f"{'효과 0(null)' if null else '본 설정(main)'}: 평균 추정 {np.mean(est):.4f}(로그), SD {np.std(est):.4f}, "
      f"유의 판정 비율 {rej/200:.0%} ({'거짓 양성률, 5% 근처 기대' if null else '검정력'}), 95% CI 포함률 {cov/200:.0%}")
txt = "\n".join(out); print("\n".join(out[-4:]))
(R / "validation_report_v2.txt").write_text(txt, encoding="utf-8")
