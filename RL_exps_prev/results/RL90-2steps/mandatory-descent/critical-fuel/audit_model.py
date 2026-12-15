from collections import Counter
import math
import numpy as np
from common import HERE,read,write,sha,rows,env,step,Status,restore,MOVES
from learner import merge,estimates,fit
from domain import allowed_state,core
from control import Public
def scalar(x,gp,h):
    z=[max(-6,min(6,(float(x[j])-m)/s)) for j,m,s in zip(h["ix"],h["mean"],h["sd"])]
    hidden=[math.tanh(b+sum(z[i]*h["w1"][i][k] for i in range(len(z)))) for k,b in enumerate(h["b1"])]
    delta=3*math.tanh(h["b2"]+sum(t*w for t,w in zip(hidden,h["w2"])));gp=max(.0001,min(.9999,float(gp)))
    return 1/(1+math.exp(-math.log(gp/(1-gp))-h["alpha"]*delta))
def main():
    d=merge(range(229,233));heads=read(HERE/"heads.json")["heads"];rng=np.random.default_rng(354230);errs={}
    for m,h in heads.items():
        pp=estimates(d,h);delta=[]
        for i in rng.choice(len(pp),min(256,len(pp)),replace=False):
            for a in range(8):
                t=scalar(d["x"][i,a],d["gp"][i,a],h)
                if a==d["reverse"][i]:t=float(d["reverse_label"][i])
                delta.append(abs(t-pp[i,a]))
        assert max(delta)<2e-6;errs[m]=dict(calls=len(delta),maximum=float(max(delta)))
    cfg=read(HERE/"choice.json") if (HERE/"choice.json").exists() else dict(heads=heads,threshold=.15,terminal_head=read(HERE/"terminal-fit.json")["terminal_head"])
    aliases=[];c=Counter()
    for r in rows(229)+rows(230):
        if len(aliases)>=12:break
        rec=read(HERE/f"samples-{r['name'].split('-')[1][-3:]}"/(r["name"]+".json"))
        for es in rec["observations"].values():
            if len(aliases)>=12:break
            v=restore(es["obs"]);old=tuple(es["old"]);pred=Public(cfg).scores(v,old);g=r["grid"];done=False
            for y,l in enumerate(v.memory):
                if done:break
                for x,ch in enumerate(l):
                    if ch!="?" or g[y][x] not in "#." or not(0<x<len(l)-1 and 0<y<len(g)-1):continue
                    new=g.copy();ll=list(new[y]);ll[x]="#" if ll[x]=="." else ".";new[y]="".join(ll)
                    try:
                        e=env(dict(r,grid=new));prev=(None,None);model=Public(cfg)
                        for a in es["word"]:model.scores(e.view);prev=step(e,int(a))
                        if e.status is not Status.RUNNING or e.view!=v or prev!=old:continue
                    except (AssertionError,ValueError,KeyError):continue
                    assert allowed_state(e.view,prev);assert np.array_equal(pred,model.scores(e.view))
                    aliases.append(dict(name=r["name"],key=es["key"],amend=[x,y,g[y][x],ll[x]],ordinary_argmax=int(pred.argmax()),same_scores=True))
                    done=True;break
            if done:break
    assert len(aliases)>=8
    initial=fit(merge(range(201,217)),"full");assert initial==read(HERE/"preliminary.json")
    training=merge(range(201,229));uncalibrated=read(HERE/"uncalibrated.json")
    for name,expected in uncalibrated.items():assert fit(training,name)==expected
    write(HERE/"model-audit.json",dict(arithmetic=errs,aliases=aliases,features=sha(HERE/"features.py"),heads=sha(HERE/"heads.json"),
        training_replay_exact=["preliminary","full","native","no_named"]))
    print("model arithmetic and hidden-map identity",errs,len(aliases),flush=True)
if __name__=="__main__":main()
