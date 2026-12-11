"""
이직률 기준값 산출: KOSIS 「사업체노동력조사」(고용노동부) 산업/규모별 고용 (DT_118N_MON056), 2022.12~2023.12 월별
연간 자발적 이직률(상용) = 2023년 1~12월 자발적 이직자(상용) 합계 / 2022.12~2023.12 상용근로자 평균
출력: turnover_benchmark.csv
"""
import re, glob
import pandas as pd
from pathlib import Path
R = Path(__file__).parent
f = [p for p in glob.glob(str(R / "data" / "KOSIS_*.xls")) if "2212" in p][0]   # macOS 한글 파일명(NFD) 대응
t = open(f, "rb").read().decode("cp949")          # KOSIS XML 스프레드시트(EUC-KR)
rows = [[re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<Cell[^>]*>(.*?)</Cell>", r, re.S)]
        for r in re.findall(r"<Row[^>]*>(.*?)</Row>", t, re.S)]
h = [i for i, r in enumerate(rows) if r and r[0] == "산업분류"][0]
cols = rows[h]
d = pd.DataFrame(rows[h + 1:]).iloc[:, :len(cols)]; d.columns = cols
d = d[d["항목"].notna() & d["항목"].str.contains(r"\[", na=False)].copy()
d["산업분류"] = d["산업분류"].replace("", None).ffill()
d["규모"] = d["규모"].replace("", None); d["규모"] = d.groupby("산업분류")["규모"].ffill()
months = [c for c in d.columns if "월" in str(c)]
for c in months: d[c] = pd.to_numeric(d[c].str.replace(",", ""), errors="coerce")
m23 = [c for c in months if c.startswith("2023")]
out = []
for ind in ["전체", "J.정보통신업(58~63)", "K.금융 및 보험업(64~66)"]:
    for sz in ["전체", "300인미만", "300인이상"]:
        s = d[(d["산업분류"] == ind) & (d["규모"] == sz)].set_index("항목")
        emp = s.loc["근로자_상용[명]", months].mean()
        out.append({"산업": ind, "규모": sz, "상용근로자_평균": round(emp),
                    "연간_자발적이직률_상용(%)": round(s.loc["자발적_상용[명]", m23].sum() / emp * 100, 1),
                    "연간_전체이직률_상용(%)": round(s.loc["이직자_상용[명]", m23].sum() / emp * 100, 1)})
res = pd.DataFrame(out); print(res.to_string(index=False))
res.to_csv(R / "turnover_benchmark.csv", index=False, encoding="utf-8-sig")
