"""보강 분석: (1) T-learner 결과모형의 교차검증 성능 (2) DiD 잔차 점검"""
import json, numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Noto Sans CJK KR"; plt.rcParams["axes.unicode_minus"]=False
panel=pd.read_csv("data/panel_quarterly.csv"); emp=pd.read_csv("data/employee_survey.csv"); panel["ly"]=np.log(panel.throughput)
R=json.load(open("out/results.json",encoding="utf-8"))
tp=panel[panel.dept_treat==1].copy(); tp["x"]=tp.license*tp.post
def within(d,cols,it=40):
    d=d.copy()
    for _ in range(it):
        for g in ("emp_id","t"):
            for c in cols: d[c]=d[c]-d.groupby(g)[c].transform("mean")
    return d
w=within(tp,["ly","x"]); m=smf.ols("ly ~ x - 1",w).fit()
res=m.resid
# 개인·분기 FE 흡수 후 자유도 보정 없이 잔차 점검
bp=het_breuschpagan(res, np.column_stack([np.ones(len(w)), w.x, tp.post.values, tp.license.values]))
qmean=pd.Series(res.values,index=tp.t.values).groupby(level=0).mean()
lic_post_mean=pd.DataFrame({"r":res.values,"g":(tp.license.astype(str)+"_"+tp.post.astype(str)).values}).groupby("g").r.std()
# 잔차 1차 자기상관(개인 내)
tp2=tp.assign(r=res.values).sort_values(["emp_id","t"]); tp2["r_lag"]=tp2.groupby("emp_id").r.shift()
ac=tp2[["r","r_lag"]].dropna().corr().iloc[0,1]
chk={"skew":float(stats.skew(res)),"kurtosis_excess":float(stats.kurtosis(res)),"bp_p":float(bp[1]),
     "resid_sd_by_group":{k:float(v) for k,v in lic_post_mean.items()},"quarter_mean_max_abs":float(qmean.abs().max()),"ar1":float(ac),
     "n":int(len(res))}
fig,ax=plt.subplots(1,2,figsize=(7,2.8))
stats.probplot(res,dist="norm",plot=ax[0]); ax[0].set_title("잔차 Q-Q 그림",fontsize=10); ax[0].get_lines()[0].set_markersize(2)
ax[1].scatter(m.fittedvalues,res,s=2,alpha=0.3,color="#534AB7"); ax[1].axhline(0,color="#888",lw=0.8); ax[1].set_title("적합값 대비 잔차",fontsize=10)
ax[1].set_xlabel("적합값(편차)"); ax[1].set_ylabel("잔차")
for a in ax:
    for s in ("top","right"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("out/fig/figA_resid.png",dpi=200)
# T-learner 결과모형 교차검증 성능
g=tp.groupby(["emp_id","dept_id","license","post"]).ly.mean().unstack().dropna().reset_index(); g["dd"]=g[1]-g[0]
pre=panel[panel.post==0].groupby("emp_id").throughput.mean().rename("pre_thr")
p=g.merge(emp[["emp_id","job_type","tenure_2025","grade_num","age_2025","pre_perf_grade","gender"]],on="emp_id").merge(pre.reset_index(),on="emp_id")
p["perf_num"]=p.pre_perf_grade.map({"S":5,"A":4,"B":3,"C":2,"D":1}); p["routine"]=(p.job_type=="정형").astype(int); p["female"]=(p.gender=="여").astype(int)
feats=["routine","tenure_2025","grade_num","age_2025","perf_num","female","pre_thr"]
out={}
for arm in (1,0):
    a=p[p.license==arm].reset_index(drop=True); pred=np.zeros(len(a))
    for tr,te in GroupKFold(4).split(a,groups=a.dept_id):
        mdl=RandomForestRegressor(300,min_samples_leaf=10,random_state=0).fit(a.iloc[tr][feats],a.iloc[tr].dd); pred[te]=mdl.predict(a.iloc[te][feats])
    out["treated" if arm else "control"]={"n":int(len(a)),"r2":float(r2_score(a.dd,pred)),"rmse":float(np.sqrt(mean_squared_error(a.dd,pred))),"sd_y":float(a.dd.std())}
R["did_resid"]=chk; R["tlearner_cv"]=out
json.dump(R,open("out/results.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print(json.dumps(chk,ensure_ascii=False,indent=1)); print(json.dumps(out,indent=1))
