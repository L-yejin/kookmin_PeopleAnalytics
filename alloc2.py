import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Noto Sans CJK KR"; plt.rcParams["axes.unicode_minus"]=False
panel=pd.read_csv("data/panel_quarterly.csv"); emp=pd.read_csv("data/employee_survey.csv")
gt=pd.read_csv("out/tables/group_effects.csv"); R=json.load(open("out/results.json"))
emp["grp"]=(emp.job_type+"·"+np.where(emp.tenure_2025<=3,"근속3년이하","근속3년초과")+"·"+np.select([emp.pre_perf_grade.isin(["S","A"]),emp.pre_perf_grade.isin(["C","D"])],["고성과","저성과"],"중간"))
pre=panel[panel.post==0].groupby("emp_id").throughput.mean().rename("pre_thr")
active=panel[panel.t==3].emp_id.unique()
pool=emp[emp.emp_id.isin(active)].join(pre,on="emp_id").copy()
pool["est_eff"]=pool.grp.map(dict(zip(gt["집단"],gt.est))).fillna(R["rq1"]["lottery"]["est"])
tr=pd.read_csv("truth/true_effects_main.csv").set_index("emp_id").true_tau_pct; pool["true_eff"]=pool.emp_id.map(tr)
N=len(pool)
def hybrid(seats, share=0.8, seed=2):
    o=pool.sort_values(["est_eff","pre_thr"],ascending=False).index
    k=int(round(seats*share)); first=list(o[:k]); rest=pool.drop(first).sample(seats-k,random_state=seed).index
    return first+list(rest)
def quota(seats):
    # 효과 기반 + 연령대별 최소 비율 보장(재직 비율의 50% 이상)
    o=pool.sort_values(["est_eff","pre_thr"],ascending=False)
    sel=[]
    for ag,sub in o.groupby("age_group"):
        need=int(np.ceil(seats*(len(sub)/N)*0.5)); sel+=list(sub.index[:need])
    rem=o.drop(sel); sel+=list(rem.index[:seats-len(sel)]); return sel
rules={"직급 순":lambda s: pool.sort_values(["grade_num","tenure_2025"],ascending=False).index[:s],
       "무작위":lambda s: pool.sample(frac=1,random_state=1).index[:s],
       "효과 기반":lambda s: pool.sort_values(["est_eff","pre_thr"],ascending=False).index[:s],
       "효과 기반+연령 보정":quota}
rows=[]
for seats in (400,600,800,N):
    for rn,f in rules.items():
        sel=pool.loc[f(seats)]
        rows.append({"seats":seats,"rule":rn,"gain_est":float((sel.est_eff*sel.pre_thr).sum()*4),"gain_true":float((sel.true_eff*sel.pre_thr).sum()*4),
                     "per_seat":float((sel.est_eff*sel.pre_thr).sum()*4/seats),
                     "female":float((sel.gender=="여").mean()),"age45":float((sel.age_2025>=45).mean()),"newbie":float((sel.tenure_2025<=3).mean()),
                     "routine":float((sel.job_type=="정형").mean())})
sim=pd.DataFrame(rows); sim.to_csv("out/tables/allocation_sim2.csv",index=False,encoding="utf-8-sig")
R["alloc2"]=rows; R["alloc_pool"]["n"]=N
# 기준선: 연간 총 처리량
R["alloc_base_annual"]=float(pool.pre_thr.sum()*4)
json.dump(R,open("out/results.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print(sim.round(3).to_string())
# 그림
fig,ax=plt.subplots(figsize=(6.6,3.3)); xs=np.arange(3); wd=0.2; cols=["#888888","#B3B3B3","#534AB7","#0F6E56"]
for i,(rn,cc) in enumerate(zip(rules,cols)):
    v=sim[(sim.rule==rn)&(sim.seats<N)].gain_est.values/1000
    ax.bar(xs+(i-1.5)*wd,v,wd,color=cc,label=rn)
    for xx,vv in zip(xs+(i-1.5)*wd,v): ax.text(xx,vv+0.4,f"{vv:.0f}",ha="center",fontsize=7.5)
ax.set_xticks(xs); ax.set_xticklabels(["400석","600석","800석"]); ax.set_ylabel("연간 추가 처리량(천 건)")
ax.set_title("효과 기반 배분이 같은 좌석으로 가장 큰 추가 처리량을 낸다",fontsize=11); ax.legend(fontsize=7.5,frameon=False,ncol=2)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("out/fig/fig3_allocation.png",dpi=200)
