"""
기말 개인프로젝트 본 분석: 생성형 AI 업무도구 도입 효과와 라이선스 배분 전략
데이터: 연구자 생성 가상데이터(data/), 이직률 기준값만 고용노동부 사업체노동력조사(실데이터)
분석: RQ1 DiD(부서 ITT·부서 내 추첨·이벤트 스터디·품질·직무유형 조절)
      RQ4 집단별 효과(집단별 DiD + T-learner) + 라이선스 배분 시뮬레이션
      RQ2 SEM(측정모형·구조모형·간접효과 부트스트랩·다집단)
      RQ3 Cox 비례위험(+비례위험 가정 점검, KM 곡선)
      민감도: 이직률 9.3%·11.4% 재생성, 대안 추정량
출력: out/results.json, out/fig/*.png, out/tables/*.csv
"""
import json, warnings, importlib.util
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import semopy
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["axes.unicode_minus"] = False
R = Path(__file__).parent
OUT = R / "out"; FIG = OUT / "fig"; TAB = OUT / "tables"
for d in (OUT, FIG, TAB): d.mkdir(exist_ok=True, parents=True)
RES = {}
rng = np.random.default_rng(7)
C1, C2, C3, GR = "#534AB7", "#0F6E56", "#D85A30", "#888888"

panel = pd.read_csv(R / "data/panel_quarterly.csv")
emp = pd.read_csv(R / "data/employee_survey.csv")
panel["ly"] = np.log(panel.throughput)

# ---------------------------------------------------------------- 공통 함수
def within(d, cols, fe=("emp_id", "t"), it=40):
    d = d.copy()
    for _ in range(it):
        for g in fe:
            for c in cols: d[c] = d[c] - d.groupby(g)[c].transform("mean")
    return d

def did_fit(d, x="x", y="ly"):
    w = within(d, [y, x])
    m = smf.ols(f"{y} ~ {x} - 1", w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(w.dept_id)[0]})
    return m, w

def wild_cluster_boot(w, x="x", y="ly", B=999):
    """Rademacher 와일드 클러스터 부트스트랩(귀무가설 제약, WCR) p값과 백분위 CI"""
    cl = pd.factorize(w.dept_id)[0]; G = cl.max() + 1
    X = w[x].values; Y = w[y].values
    b = (X @ Y) / (X @ X)
    resid0 = Y                      # H0: b=0 제약 잔차
    def tstat(yy):
        bb = (X @ yy) / (X @ X); e = yy - bb * X
        s = np.bincount(cl, weights=X * e); se = np.sqrt((s ** 2).sum()) / (X @ X) * np.sqrt(G / (G - 1))
        return bb / se, bb
    t0, _ = tstat(Y)
    tb = []; bs = []
    resid1 = Y - b * X
    for _ in range(B):
        v = rng.choice([-1, 1], G)[cl]
        tb.append(tstat(resid0 * v)[0])
        bs.append(tstat(b * X + resid1 * v)[1])
    p = np.mean(np.abs(tb) >= abs(t0))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return p, lo, hi

def pct(b): return float(np.expm1(b))

# ---------------------------------------------------------------- 0. 기술통계·균형
pre_thr = panel[panel.post == 0].groupby("emp_id").throughput.mean().rename("pre_thr")
e = emp.join(pre_thr, on="emp_id")
desc = {
    "n_emp": int(len(emp)), "n_dept": int(emp.dept_id.nunique()),
    "n_treat_dept": int(emp[emp.dept_treat == 1].dept_id.nunique()),
    "n_treat_emp": int(emp.dept_treat.sum()), "n_license": int(emp.license.sum()),
    "panel_rows": int(len(panel)),
    "turnover_2025": float(emp.left_before_adoption.mean()),
    "female": float((emp.gender == "여").mean()),
    "routine_share": float((emp.job_type == "정형").mean()),
    "w2_response": float(emp.loc[emp.event_12m.fillna(1) == 0, "w2_ti1"].notna().mean()),
}
RES["desc"] = desc
cov = ["tenure_2025", "age_2025", "grade_num", "pre_thr"]
def smd_tab(df, g):
    t = df.groupby(g)[cov].mean().T; t["SMD"] = (t[1] - t[0]) / df[cov].std(); return t
b1 = smd_tab(e, "dept_treat"); b2 = smd_tab(e[e.dept_treat == 1], "license")
bal = pd.concat({"부서간": b1, "부서내": b2}, axis=1).round(3)
bal.to_csv(TAB / "balance.csv", encoding="utf-8-sig")
RES["balance"] = {k: {"dept": float(b1.loc[k, "SMD"]), "lottery": float(b2.loc[k, "SMD"])} for k in cov}

# ---------------------------------------------------------------- RQ1 생산성
post = panel[panel.post == 1]
naive = post[post.license == 1].throughput.mean() / post[post.license == 0].throughput.mean() - 1
d_all = panel.assign(x=panel.dept_treat * panel.post)
m_itt, w_itt = did_fit(d_all)
p_itt, lo_itt, hi_itt = wild_cluster_boot(w_itt)
tr_panel = panel[panel.dept_treat == 1].copy(); tr_panel["x"] = tr_panel.license * tr_panel.post
m_lot, w_lot = did_fit(tr_panel)
p_lot, lo_lot, hi_lot = wild_cluster_boot(w_lot)
RES["rq1"] = {
    "naive": float(naive),
    "itt": {"est": pct(m_itt.params.x), "lo": pct(m_itt.params.x - 1.96 * m_itt.bse.x), "hi": pct(m_itt.params.x + 1.96 * m_itt.bse.x),
            "p": float(m_itt.pvalues.x), "wcb_p": float(p_itt), "wcb_lo": pct(lo_itt), "wcb_hi": pct(hi_itt)},
    "lottery": {"est": pct(m_lot.params.x), "lo": pct(m_lot.params.x - 1.96 * m_lot.bse.x), "hi": pct(m_lot.params.x + 1.96 * m_lot.bse.x),
                "p": float(m_lot.pvalues.x), "wcb_p": float(p_lot), "wcb_lo": pct(lo_lot), "wcb_hi": pct(hi_lot)},
}
# 대안 추정량: 개인별 사후-사전 평균 차이
g = tr_panel.groupby(["emp_id", "dept_id", "license", "post"]).ly.mean().unstack().dropna().reset_index(); g["dd"] = g[1] - g[0]
m_fd = smf.ols("dd ~ license", g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.dept_id)[0]})
RES["rq1"]["alt_fd"] = {"est": pct(m_fd.params.license), "p": float(m_fd.pvalues.license)}

# 이벤트 스터디(부서 내 추첨 표본, 기준 t=-1)
ev = tr_panel.copy()
ks = [k for k in range(-4, 4) if k != -1]
for k in ks: ev[f"e{k+4}"] = ((ev.t == k) & (ev.license == 1)).astype(float)
cols = [f"e{k+4}" for k in ks]
w = within(ev, ["ly"] + cols)
m_ev = smf.ols("ly ~ " + "+".join(cols) + " - 1", w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(w.dept_id)[0]})
evt = pd.DataFrame({"t": ks, "b": [m_ev.params[c] for c in cols], "se": [m_ev.bse[c] for c in cols]})
evt = pd.concat([evt, pd.DataFrame({"t": [-1], "b": [0.0], "se": [0.0]})]).sort_values("t")
pre_test = m_ev.f_test(" = 0, ".join(cols[:3]) + " = 0")
RES["rq1"]["event"] = {"pre_F_p": float(pre_test.pvalue), "coefs": {int(r.t): pct(r.b) for r in evt.itertuples()}}
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.axhline(0, color=GR, lw=0.8); ax.axvline(-0.5, color=GR, lw=0.8, ls="--")
ax.errorbar(evt.t, np.expm1(evt.b) * 100, yerr=1.96 * evt.se * 100, fmt="o", color=C1, capsize=3)
qlab = ["25Q1", "25Q2", "25Q3", "25Q4", "26Q1", "26Q2", "26Q3", "26Q4"]
ax.set_xticks(range(-4, 4)); ax.set_xticklabels(qlab)
ax.set_ylabel("처리량 차이(%) · 당첨-미당첨"); ax.set_title("도입 전 차이는 0 근처, 도입 후 약 10% 증가", fontsize=11)
ax.text(-0.45, ax.get_ylim()[1] * 0.85, "도입(2026Q1)", fontsize=9, color=GR)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "fig1_event_study.png", dpi=200); plt.close(fig)

# 품질(재작업률)
tr_panel["lrw"] = np.log(tr_panel.rework_rate_pct)
m_rw, _ = did_fit(tr_panel, y="lrw")
# 직무유형 조절(TTF)
res_jt = {}
for jt in ("정형", "비정형"):
    s = tr_panel[tr_panel.job_type == jt]
    m, _ = did_fit(s); res_jt[jt] = {"est": pct(m.params.x), "lo": pct(m.params.x - 1.96 * m.bse.x), "hi": pct(m.params.x + 1.96 * m.bse.x)}
    s2 = s.copy(); m2, _ = did_fit(s2, y="lrw"); res_jt[jt]["rework"] = pct(m2.params.x); res_jt[jt]["rework_p"] = float(m2.pvalues.x)
tt = tr_panel.copy(); tt["xr"] = tt.x * (tt.job_type == "정형")
w = within(tt, ["ly", "x", "xr"])
m_int = smf.ols("ly ~ x + xr - 1", w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(w.dept_id)[0]})
RES["rq1"]["rework_all"] = {"est": pct(m_rw.params.x), "p": float(m_rw.pvalues.x)}
RES["rq1"]["by_jobtype"] = res_jt
RES["rq1"]["jobtype_interaction"] = {"diff_logpt": float(m_int.params.xr), "p": float(m_int.pvalues.xr)}

# ---------------------------------------------------------------- RQ4 집단별 효과
def grp(df):
    return (df.job_type + "·" + np.where(df.tenure_2025 <= 3, "근속3년이하", "근속3년초과") + "·" +
            np.select([df.pre_perf_grade.isin(["S", "A"]), df.pre_perf_grade.isin(["C", "D"])], ["고성과", "저성과"], "중간"))
emp["grp"] = grp(emp)
tp = tr_panel.merge(emp[["emp_id", "grp", "tenure_2025"]], on="emp_id")
rows = []
for gname, s in tp.groupby("grp"):
    n = s.emp_id.nunique(); nl = s[s.license == 1].emp_id.nunique()
    if n < 20 or nl < 8 or (n - nl) < 6: continue
    m, w = did_fit(s)
    rows.append({"집단": gname, "n": n, "est": pct(m.params.x), "lo": pct(m.params.x - 1.96 * m.bse.x), "hi": pct(m.params.x + 1.96 * m.bse.x)})
gt = pd.DataFrame(rows).sort_values("est", ascending=False)

# T-learner (부서 단위 교차적합): 개인 Δ로그처리량을 결과로, 처치군·통제군 모형 각각
person = g.merge(emp[["emp_id", "job_type", "tenure_2025", "grade_num", "age_2025", "pre_perf_grade", "gender", "grp"]], on="emp_id")
person = person.merge(pre_thr.reset_index(), on="emp_id")
person["perf_num"] = person.pre_perf_grade.map({"S": 5, "A": 4, "B": 3, "C": 2, "D": 1})
person["routine"] = (person.job_type == "정형").astype(int); person["female"] = (person.gender == "여").astype(int)
feats = ["routine", "tenure_2025", "grade_num", "age_2025", "perf_num", "female", "pre_thr"]
person["cate"] = np.nan
gkf = GroupKFold(n_splits=4)
for trn, tst in gkf.split(person, groups=person.dept_id):
    a = person.iloc[trn]
    m1 = RandomForestRegressor(300, min_samples_leaf=10, random_state=0).fit(a[a.license == 1][feats], a[a.license == 1].dd)
    m0 = RandomForestRegressor(300, min_samples_leaf=10, random_state=0).fit(a[a.license == 0][feats], a[a.license == 0].dd)
    b = person.iloc[tst]
    person.loc[person.index[tst], "cate"] = m1.predict(b[feats]) - m0.predict(b[feats])
tl = person.groupby("grp").cate.mean().apply(np.expm1)
gt["tlearner"] = gt["집단"].map(tl)
truth = pd.read_csv(R / "truth/true_effects_main.csv").merge(emp[["emp_id", "grp"]], on="emp_id")
gt["truth"] = gt["집단"].map(truth.groupby("grp").true_tau_pct.mean())   # 부록 검증용
gt.to_csv(TAB / "group_effects.csv", index=False, encoding="utf-8-sig")
RES["rq4"] = {"groups": gt.to_dict("records"),
              "rank_corr_did_tlearner": float(gt[["est", "tlearner"]].corr("spearman").iloc[0, 1]),
              "rank_corr_did_truth": float(gt[["est", "truth"]].corr("spearman").iloc[0, 1]),
              "tlearner_feature_importance": None}
fi = RandomForestRegressor(300, min_samples_leaf=10, random_state=0).fit(person[person.license == 1][feats], person[person.license == 1].dd).feature_importances_
RES["rq4"]["tlearner_feature_importance"] = dict(zip(feats, map(float, fi)))

fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(gt) + 0.9))
yy = np.arange(len(gt))[::-1]
ax.errorbar(gt.est * 100, yy, xerr=[(gt.est - gt.lo) * 100, (gt.hi - gt.est) * 100], fmt="o", color=C1, capsize=3, label="집단별 DiD (95% CI)")
ax.scatter(gt.tlearner * 100, yy, marker="x", color=C3, zorder=3, label="T-learner 평균")
ax.set_yticks(yy); ax.set_yticklabels(gt["집단"], fontsize=8.5); ax.axvline(0, color=GR, lw=0.8)
ax.set_xlabel("라이선스 효과(처리량 증가율, %)"); ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.set_title("정형·저근속·저성과 집단의 효과가 가장 크다", fontsize=11)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "fig2_group_effects.png", dpi=200); plt.close(fig)

# 라이선스 배분 시뮬레이션 (전사 1,200명 중 2026년 말 재직자, 좌석 수별)
active = panel[panel.t == 3].emp_id.unique()
pool = emp[emp.emp_id.isin(active)].join(pre_thr, on="emp_id").copy()
est_map = dict(zip(gt["집단"], gt.est))
fallback = float(RES["rq1"]["lottery"]["est"])
pool["est_eff"] = pool.grp.map(est_map).fillna(fallback)
true_map = truth.set_index("emp_id").true_tau_pct
pool["true_eff"] = pool.emp_id.map(true_map)            # 검증 전용: 실제 효과(라이선스 받았을 때)
# 실제효과는 라이선스 미보유자에도 '받았다면' 값이 생성되어 있음
rules = {
    "직급 순(부장→사원)": pool.sort_values(["grade_num", "tenure_2025"], ascending=False).index,
    "무작위(균등)": pool.sample(frac=1, random_state=1).index,
    "효과 기반(집단 추정치)": pool.sort_values(["est_eff", "pre_thr"], ascending=False).index,
}
sim = []
for seats in (400, 600, 800):
    for rname, order in rules.items():
        sel = pool.loc[order[:seats]]
        gain_est = float((sel.est_eff * sel.pre_thr).sum() * 4)      # 연간(4분기) 추가 처리건수, 추정치 기준
        gain_true = float((sel.true_eff * sel.pre_thr).sum() * 4)     # 실제값 기준(부록)
        sim.append({"seats": seats, "rule": rname, "gain_est": gain_est, "gain_true": gain_true,
                    "female_share": float((sel.gender == "여").mean()), "age45_share": float((sel.age_2025 >= 45).mean()),
                    "routine_share": float((sel.job_type == "정형").mean()), "newbie_share": float((sel.tenure_2025 <= 3).mean())})
sim = pd.DataFrame(sim); sim.to_csv(TAB / "allocation_sim.csv", index=False, encoding="utf-8-sig")
RES["alloc"] = sim.to_dict("records")
RES["alloc_pool"] = {"n": int(len(pool)), "female": float((pool.gender == "여").mean()), "age45": float((pool.age_2025 >= 45).mean()),
                     "routine": float((pool.job_type == "정형").mean()), "newbie": float((pool.tenure_2025 <= 3).mean())}
fig, ax = plt.subplots(figsize=(6.4, 3.2))
xs = np.arange(3); wd = 0.26; cols3 = [GR, "#B3B3B3", C1]
for i, (rname, cc) in enumerate(zip(rules, cols3)):
    v = sim[sim.rule == rname].gain_est.values / 1000
    ax.bar(xs + (i - 1) * wd, v, wd, color=cc, label=rname)
    for xx, vv in zip(xs + (i - 1) * wd, v): ax.text(xx, vv + 0.3, f"{vv:.1f}", ha="center", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(["400석", "600석", "800석"]); ax.set_ylabel("연간 추가 처리량(천 건)")
ax.set_title("같은 좌석 수에서 효과 기반 배분의 추가 처리량이 가장 크다", fontsize=11); ax.legend(fontsize=8, frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "fig3_allocation.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- RQ2 SEM
s = emp[emp.dept_treat == 1].dropna(subset=[c for c in emp if c.startswith("w2_")]).copy()
for c in ("jr", "jd", "eng", "bur", "ti"):
    s[f"pre_{c}"] = s[[f"w1_{c}{k}" for k in (1, 2, 3)]].mean(axis=1)
s["routine"] = (s.job_type == "정형").astype(float); s["license"] = s.license.astype(float)
num = [c for c in s if c.startswith("w2_")] + [f"pre_{c}" for c in ("jr", "jd", "eng", "bur", "ti")] + ["license"]
s[num] = s[num].astype(float)
MEAS = """
JR =~ w2_jr1 + w2_jr2 + w2_jr3
JD =~ w2_jd1 + w2_jd2 + w2_jd3
ENG =~ w2_eng1 + w2_eng2 + w2_eng3
BUR =~ w2_bur1 + w2_bur2 + w2_bur3
TI =~ w2_ti1 + w2_ti2 + w2_ti3
"""
STRUCT = """
JR ~ a1*license + pre_jr
JD ~ a2*license + pre_jd
ENG ~ b1*JR + b2*JD + pre_eng
BUR ~ b3*JR + b4*JD + pre_bur
TI ~ c1*ENG + c2*BUR + pre_ti
"""
cfa = semopy.Model(MEAS); cfa.fit(s[num])
ins = cfa.inspect(std_est=True); ld = ins[(ins.op == "~") & (ins.rval.isin(["JR", "JD", "ENG", "BUR", "TI"]))]
rel = {}
for f in ("JR", "JD", "ENG", "BUR", "TI"):
    l = ld[ld.rval == f]["Est. Std"].astype(float).values
    cr = l.sum() ** 2 / (l.sum() ** 2 + (1 - l ** 2).sum()); ave = (l ** 2).mean()
    items = [c for c in s if c.startswith("w2_" + f.lower())]
    it = s[items]; alpha = len(items) / (len(items) - 1) * (1 - it.var().sum() / it.sum(axis=1).var())
    rel[f] = {"alpha": float(alpha), "CR": float(cr), "AVE": float(ave), "loadings": list(map(float, l))}
st_cfa = semopy.calc_stats(cfa).T
RES["sem_cfa"] = {"rel": rel, "fit": {k: float(st_cfa.loc[k].iloc[0]) for k in ("chi2", "DoF", "CFI", "TLI", "RMSEA") if k in st_cfa.index}}
# 판별타당도: 잠재변수 간 상관 vs sqrt(AVE)
lv = ["JR", "JD", "ENG", "BUR", "TI"]
cov_lv = cfa.inspect(std_est=True); cov_lv = cov_lv[(cov_lv.op == "~~") & cov_lv.lval.isin(lv) & cov_lv.rval.isin(lv) & (cov_lv.lval != cov_lv.rval)]
RES["sem_cfa"]["max_latent_corr"] = float(cov_lv["Est. Std"].astype(float).abs().max())
RES["sem_cfa"]["min_sqrt_ave"] = float(min(np.sqrt(v["AVE"]) for v in rel.values()))

sem = semopy.Model(MEAS + STRUCT); sem.fit(s[num])
ins = sem.inspect(std_est=True)
paths = ins[(ins.op == "~") & ~ins.rval.str.startswith("w2_") & ins.lval.isin(lv)][["lval", "rval", "Estimate", "Std. Err", "Est. Std", "p-value"]]
paths = paths[~paths.lval.str.startswith("w2_")]
paths.to_csv(TAB / "sem_paths.csv", index=False, encoding="utf-8-sig")
st = semopy.calc_stats(sem).T
RES["sem"] = {"n": int(len(s)), "fit": {k: float(st.loc[k].iloc[0]) for k in ("chi2", "DoF", "CFI", "TLI", "RMSEA", "GFI") if k in st.index},
              "paths": [{"to": r.lval, "from": r.rval, "b": float(r.Estimate), "beta": float(r._5), "p": float(r._6) if r._6 != "-" else None}
                        for r in paths.itertuples()]}
# SRMR 직접 계산
try:
    implied = sem.calc_sigma()[0]; obs_names = sem.vars["observed"]
    S = np.cov(s[obs_names].values.T)
    dS = np.sqrt(np.diag(S)); Sr = S / np.outer(dS, dS); Ir = implied / np.outer(dS, dS)
    iu = np.triu_indices(len(obs_names))
    RES["sem"]["fit"]["SRMR"] = float(np.sqrt(np.mean((Sr - Ir)[iu] ** 2)))
except Exception as ex:
    RES["sem"]["fit"]["SRMR"] = None

# 간접효과 부트스트랩
def coef(m, lval, rval):
    t = m.inspect(); r = t[(t.lval == lval) & (t.rval == rval) & (t.op == "~")]; return float(r.Estimate.iloc[0])
def indirect(m):
    a1, a2 = coef(m, "JR", "license"), coef(m, "JD", "license")
    b1, b2, b3, b4 = coef(m, "ENG", "JR"), coef(m, "ENG", "JD"), coef(m, "BUR", "JR"), coef(m, "BUR", "JD")
    c1, c2 = coef(m, "TI", "ENG"), coef(m, "TI", "BUR")
    return {"L→JR→ENG": a1 * b1, "L→JD→BUR": a2 * b4,
            "L→JR→ENG→TI": a1 * b1 * c1, "L→JR→BUR→TI": a1 * b3 * c2,
            "L→JD→ENG→TI": a2 * b2 * c1, "L→JD→BUR→TI": a2 * b4 * c2,
            "L→TI(총간접)": a1 * (b1 * c1 + b3 * c2) + a2 * (b2 * c1 + b4 * c2)}
point = indirect(sem); boots = {k: [] for k in point}
for bi in range(300):
    sb = s.sample(len(s), replace=True, random_state=bi)
    mb = semopy.Model(MEAS + STRUCT)
    try:
        mb.fit(sb[num]); ib = indirect(mb)
        for k in ib: boots[k].append(ib[k])
    except Exception:
        pass
RES["sem_indirect"] = {k: {"est": float(point[k]), "lo": float(np.percentile(boots[k], 2.5)), "hi": float(np.percentile(boots[k], 97.5)),
                           "n_boot": len(boots[k])} for k in point}
# 다집단: 정형/비정형 별 a1, a2
mg = {}
for jt in ("정형", "비정형"):
    sj = s[s.job_type == jt]; mj = semopy.Model(MEAS + STRUCT); mj.fit(sj[num])
    tj = mj.inspect();
    def gp(l, r):
        rr = tj[(tj.lval == l) & (tj.rval == r) & (tj.op == "~")]; return float(rr.Estimate.iloc[0]), float(rr["p-value"].iloc[0])
    mg[jt] = {"n": int(len(sj)), "a1": gp("JR", "license"), "a2": gp("JD", "license")}
RES["sem_multigroup"] = mg
# 연령 45세 이상 조절(직무요구 경로)
s45 = s.copy(); s45["old"] = (s45.age_2025 >= 45).astype(float); s45["lic_old"] = s45.license * s45.old
s45["jd_score"] = s45[["w2_jd1", "w2_jd2", "w2_jd3"]].mean(axis=1)
m45 = smf.ols("jd_score ~ license + old + lic_old + pre_jd", s45).fit(cov_type="HC1")
RES["sem_age"] = {"lic": float(m45.params.license), "lic_old": float(m45.params.lic_old), "p_lic_old": float(m45.pvalues.lic_old), "n_old": int(s45.old.sum())}

# ---------------------------------------------------------------- RQ3 Cox
c = emp[emp.left_before_adoption == 0].copy()
c["routine"] = (c.job_type == "정형").astype(int); c["female"] = (c.gender == "여").astype(int)
c["group"] = np.select([c.license == 1, c.dept_treat == 1], ["당첨", "도입·미당첨"], "미도입")
c["dept_num"] = pd.factorize(c.dept_id)[0]
vars_ = ["dept_treat", "license", "tenure_2025", "grade_num", "routine", "female"]
cph = CoxPHFitter().fit(c[["duration_months", "event_12m", "dept_num"] + vars_], "duration_months", "event_12m", cluster_col="dept_num")
sm = cph.summary
RES["rq3"] = {"n": int(len(c)), "events": int(c.event_12m.sum()),
              "hr": {v: {"hr": float(sm.loc[v, "exp(coef)"]), "lo": float(sm.loc[v, "exp(coef) lower 95%"]),
                         "hi": float(sm.loc[v, "exp(coef) upper 95%"]), "p": float(sm.loc[v, "p"])} for v in vars_},
              "rate": c.groupby("group").event_12m.mean().to_dict(), "concordance": float(cph.concordance_index_)}
pht = proportional_hazard_test(cph, c[["duration_months", "event_12m", "dept_num"] + vars_], time_transform="rank")
RES["rq3"]["ph_test_min_p"] = float(pht.summary.p.min())
# 부서 내 추첨 표본만
c2 = c[c.dept_treat == 1]
cph2 = CoxPHFitter().fit(c2[["duration_months", "event_12m", "dept_num", "license", "tenure_2025", "grade_num", "routine", "female"]],
                         "duration_months", "event_12m", cluster_col="dept_num")
RES["rq3"]["lottery_hr"] = {"hr": float(cph2.summary.loc["license", "exp(coef)"]), "lo": float(cph2.summary.loc["license", "exp(coef) lower 95%"]),
                            "hi": float(cph2.summary.loc["license", "exp(coef) upper 95%"]), "p": float(cph2.summary.loc["license", "p"]),
                            "events": int(c2.event_12m.sum()), "n": int(len(c2))}
# 이직의도(설문) → 실제 이직 연결 확인
c3 = c.dropna(subset=["w1_ti1"]).copy(); c3["ti_pre"] = c3[["w1_ti1", "w1_ti2", "w1_ti3"]].mean(axis=1)
cph3 = CoxPHFitter().fit(c3[["duration_months", "event_12m", "ti_pre", "tenure_2025"]], "duration_months", "event_12m")
RES["rq3"]["ti_hr"] = {"hr": float(cph3.summary.loc["ti_pre", "exp(coef)"]), "p": float(cph3.summary.loc["ti_pre", "p"])}
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for gname, cc in (("미도입", GR), ("도입·미당첨", "#B3B3B3"), ("당첨", C1)):
    k = KaplanMeierFitter().fit(c[c.group == gname].duration_months, c[c.group == gname].event_12m, label=gname)
    k.plot_survival_function(ax=ax, ci_show=False, color=cc, lw=1.8)
ax.set_ylim(0.85, 1.0); ax.set_xlabel("도입 후 개월"); ax.set_ylabel("재직 비율")
ax.set_title("12개월 재직 곡선: 집단 간 뚜렷한 차이 없음", fontsize=11); ax.legend(fontsize=8, frameon=False)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "fig5_km.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 민감도: 이직률 재설정 후 재생성
spec = importlib.util.spec_from_file_location("gen", R / "generate_v2.py"); gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
sens = []
for rate in (0.093, 0.108, 0.114):
    P = dict(gen.PARAMS); P["ANNUAL_VOLUNTARY_TURNOVER"] = rate
    pop = gen.build_population(np.random.default_rng(gen.SEED), P)
    pn, em, _ = gen.simulate(pop, np.random.default_rng(gen.SEED + 1), P)
    pn["ly"] = np.log(pn.throughput); q = pn[pn.dept_treat == 1].copy(); q["x"] = q.license * q.post
    m, _ = did_fit(q)
    cc_ = em[em.left_before_adoption == 0].copy(); cc_["routine"] = (cc_.job_type == "정형").astype(int)
    cx = CoxPHFitter().fit(cc_[["duration_months", "event_12m", "dept_treat", "license", "tenure_2025", "grade_num", "routine"]], "duration_months", "event_12m")
    sens.append({"rate": rate, "turnover_2025": float(em.left_before_adoption.mean()), "lottery_did": pct(m.params.x),
                 "lottery_p": float(m.pvalues.x), "license_hr": float(cx.summary.loc["license", "exp(coef)"]),
                 "license_hr_p": float(cx.summary.loc["license", "p"]), "events": int(cc_.event_12m.sum())})
RES["sensitivity"] = sens

json.dump(RES, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(RES, ensure_ascii=False, indent=1, default=float)[:12000])
