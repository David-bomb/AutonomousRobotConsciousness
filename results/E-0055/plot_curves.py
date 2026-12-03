import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parent


def main():
    r=json.loads((root/"results.json").read_bytes())
    with (root/"train-curve.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.2),width_ratios=(2.3,1),layout="constrained")
    colors=("#345777","#a14e2e")
    for arm,label,color in zip(("A","R"),("Прямое PPO","Обратная программа"),colors):
        y=np.array([int(v["success"])/16 for v in rows if v["arm"]==arm])
        x=np.arange(16,len(y)+1)
        ax.plot(x,np.convolve(y,np.ones(16)/16,mode="valid"),label=label,color=color,linewidth=2)
    n=r["budget"]["N"]
    for i,depth in enumerate(("87,5%","62,5%","37,5%","0%")):
        if i:
            ax.axvline(i*n/4+.5,linestyle="--",color="#888888",alpha=.7,linewidth=1)
        ax.text((i+.5)*n/4,.04,depth,ha="center",fontsize=9)
    ax.set_ylim(0,1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0,n+1)
    ax.set_xlabel("Пакет PPO (подписи внутри — доля пути свидетеля)")
    ax.set_ylabel("Доля учебных финишей на T01")
    ax.set_title("Учебные хвосты, среднее по 256 поездкам",fontsize=11)
    ax.legend(loc="lower left",bbox_to_anchor=(0,.10),frameon=False)
    phases=("RV00","RV03A","RV03R")
    ys=[r["dev"][p]["success"] for p in phases]
    rects=bx.bar(["G05","Прямое","Обратное"],ys,color=("#777777",*colors),width=.65)
    bx.bar_label(rects,padding=3)
    bx.set_ylabel("Финиши из 100")
    bx.set_ylim(0,100)
    bx.set_title("E18-dev, полный старт от A",fontsize=11)
    for panel in (ax,bx):
        panel.grid(axis="y",alpha=.16)
        panel.spines[["top","right"]].set_visible(False)
    fig.savefig(root/"learning-curves.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
