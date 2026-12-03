"""Render the paired experiment and strongest independently checked control policy."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prepare_wave3 import HERE,ROOT


def main():
    original=json.loads((ROOT/"results/RL-2steps/evaluation/paired-final.json").read_bytes())
    current=json.loads((HERE/"wave9-control/summary.json").read_bytes())["banks"]
    levels=("I","II","III")
    kinds=("original_period1","original_period2","retrained_period2")
    conditions=[original[family]["conditions"][k]["splits"] for family in ("conservative","protected") for k in kinds]
    names=("Исходные веса · износ каждый ход","Исходные веса · износ через ход","Новые веса · износ через ход")
    colors=("#76858c","#18776f","#3e67aa")*2+("#1d2938",)
    y=(6.2,5.35,4.5,2.95,2.1,1.25,-.45)
    fig,axes=plt.subplots(1,3,figsize=(12.8,6.15),sharey=True)
    fig.patch.set_facecolor("#fbfaf6");fig.subplots_adjust(left=.365,right=.978,top=.82,bottom=.16,wspace=.20)
    for ax,bank in zip(axes,levels):
        values=[r[bank]["wins"] for r in conditions]+[current[bank]["success"]]
        ax.set_facecolor("#fbfaf6");ax.set_xlim(62,95);ax.set_ylim(-1,7.05)
        ax.set_xticks([65,75,85,90]);ax.tick_params(axis="x",length=0,colors="#5c6466",labelsize=9,pad=6)
        ax.set_yticks([]);ax.grid(axis="x",color="#deded8",linewidth=.8)
        ax.axvline(90,color="#a9462d",linestyle=(0,(4,3)),linewidth=1.35)
        for yy,val,color in zip(y,values,colors):
            ax.scatter(val,yy,s=56,color=color,zorder=3)
            ax.annotate(str(val),(val,yy),xytext=(-6,0),textcoords="offset points",va="center",ha="right",
                        fontsize=11,color=color,weight="bold")
        for sep in (3.7,.5):ax.axhline(sep,color="#d8d9d3",lw=.8)
        ax.set_title("Набор "+bank,loc="left",fontsize=13,weight="bold")
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.034,.93,"Сколько лабиринтов робот прошёл из 100",fontsize=23,weight="bold",color="#1d2938")
    fig.text(.035,.877,"Каждая точка — одна замороженная политика на одной контрольной сотне.",fontsize=11,color="#4d585c")
    fig.canvas.draw()
    def fy(v):return fig.transFigure.inverted().transform(axes[0].transData.transform((0,v)))[1]
    for yy,lab in zip(y,(*names,*names,"Волна 9 · износ через ход")):
        fig.text(.047,fy(yy),lab,fontsize=11.2,va="center",color="#26343a")
    for yy,lab in ((6.75,"conservative"),(3.50,"protected"),(.14,"Лучшая последующая модель")):
        fig.text(.034,fy(yy),lab,fontsize=11.5,weight="bold",va="center",color="#1d2938")
    fig.text(.036,.062,"Пунктир обозначает цель 90/100 на каждом наборе.",fontsize=10.5,color="#8a3b29")
    fig.savefig(HERE/"period-two-comparison.png",dpi=145,facecolor=fig.get_facecolor());plt.close(fig)


if __name__=="__main__":main()
