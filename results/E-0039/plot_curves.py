"""Create the two registered learning curves from frozen results and the CSV."""
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def plot(curve,dev):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter,MaxNLocator
    budget=json.loads((HERE/"budget.json").read_bytes())
    end=budget["N"]
    x=np.array([int(r["completed"]) for r in curve])
    y=np.array([int(r["success"])/32 for r in curve])
    fig,(ax,dx)=plt.subplots(2,1,figsize=(8,6.6),layout="constrained")
    ax.plot(x,y,linewidth=.7,color="#8dabb0",alpha=.7,label="Один пакет из 32 эпизодов")
    if len(y)>=16:
        ax.plot(x[15:],np.convolve(y,np.ones(16)/16,mode="valid"),color="#11584e",linewidth=2,label="Скользящее среднее по 512 эпизодам")
    ax.set_ylabel("Финиши на T01");ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1)
    ax.set_xlabel("Завершённые учебные эпизоды")
    ax.axvline(8000,color="#795e3e",linewidth=1,linestyle="--",label="Все 8 000 геометрий пройдены впервые")
    ax.legend(loc="lower right",fontsize=8)
    pts=[("P00",0),("P02s",8),("P04a",end//4),("P04b",end//2),("P04c",end)]
    ticks=[v*32 for _,v in pts]
    vals=[dev[p]["success"] for p,_ in pts]
    dx.plot(ticks,vals,color="#27445e",marker="o")
    for j,((phase,_),xx,yy) in enumerate(zip(pts,ticks,vals)):
        delta=(4,9) if j!=1 else (8,-14)
        dx.annotate(f"{phase} · {yy}",(xx,yy),xytext=delta,textcoords="offset points",fontsize=8)
    dx.set_ylim(min(vals)-6,max(vals)+6);dx.set_xlim(-.025*ticks[-1],1.09*ticks[-1])
    dx.yaxis.set_major_locator(MaxNLocator(integer=True))
    dx.set_ylabel("Финиши из 100 на dev");dx.set_xlabel("Учебные эпизоды к моменту заморозки")
    for panel in (ax,dx):
        panel.grid(axis="y",alpha=.18);panel.spines[["right","top"]].set_visible(False)
    fig.savefig(HERE/"learning-curves.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    with (HERE/"train-curve.csv").open(newline="",encoding="utf-8") as f:
        records=list(csv.DictReader(f))
    plot(records,json.loads((HERE/"results.json").read_bytes())["dev"])
