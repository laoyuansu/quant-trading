"""Measure whether the right tail of the top decile is thinning."""
import pandas as pd, numpy as np
from pathlib import Path

OUT = Path("outputs/market/top_diagnosis/scores")
rows=[]
for f in sorted(OUT.glob("*.parquet")):
    s=pd.read_parquet(f); year=f.stem[:4]
    s=s.dropna(subset=["score","target"])
    # 关键：按【每日】算比例再平均，消除天数不同的影响
    daily={}
    contrib={}
    for d,day in s.groupby("date",observed=True):
        if len(day)<100: continue
        z=(day.target-day.target.mean())/day.target.std(ddof=0)
        thr=day.score.quantile(0.9)
        t=day[day.score>=thr]
        tz=z[day.score>=thr]
        for k in (2,3,4,5):
            daily.setdefault(k,[]).append(float((tz>k).mean()))
        tot=t.target.sum()
        if tot!=0:
            for k in (3,4,5):
                contrib.setdefault(k,[]).append(float(t.loc[tz>k,"target"].sum()/tot))
    rec={"year":year}
    for k in (2,3,4,5): rec[f"z>{k}"]=np.mean(daily[k])
    for k in (3,4,5): rec[f"contrib{k}"]=np.mean(contrib[k])
    rows.append(rec)

df=pd.DataFrame(rows)
print("=== 顶端十分位内，每日极端赢家占比（日均为单位，跨年可比）===")
print(df[["year","z>2","z>3","z>4","z>5"]].to_string(index=False,float_format=lambda x:f'{x*100:.3f}%'))
print()
print("逐年的下降幅度（2022 → 2026）:")
for k in (2,3,4,5):
    a,b=df.iloc[0][f'z>{k}'],df.iloc[-1][f'z>{k}']
    print("  z>%d: %.3f%% → %.3f%%   变化 %+.1f%%" % (k,a*100,b*100,(b/a-1)*100))
