"""Post-freeze labelled audit of identical W9 observations on both fresh physical banks."""
from common import HERE,env,step,sha,read,write,legal,MOVES
from features import public_features
from graph import args,masses,signals
from controller import Controller,probabilities
from fit import report
import json
import numpy as np

def main():
    times={0,1,2,4,7,10,14,19,25,34,46,65,90}
    ctrl=Controller();stage_results={}
    for stage in ("hold-1","hold-2"):
        modes=("connected","disconnected","uniform","rotated-messages","without-previous-message","without-previous")
        results={m:[] for m in modes};targets=[];meta=[]
        bank=[json.loads(line) for line in (HERE/(stage+".jsonl")).read_bytes().splitlines()]
        for j,row in enumerate(bank):
            trip=read(HERE/("trips-"+stage)/(row["name"]+".json"))
            actions=trip["routes"][trip["chosen"]["wave9"]]["actions"];e=env(row);old=(None,None)
            for i,astr in enumerate(actions[:max(times)+1]):
                a=int(astr);v=e.view
                if i in times:
                    pub=public_features(v,old);inpt=args(v,old)
                    learned=signals(masses(inpt,ctrl.theta));uniform=signals(masses(inpt,np.zeros(7)));zero=np.zeros_like(learned)
                    valid=legal(v);rotated=learned.copy();rotated[:,valid]=learned[:,np.roll(valid,1)]
                    no_prior=signals(masses(args(v,(None,None)),ctrl.theta))
                    for mode,edge in zip(modes,(learned,zero,uniform,rotated,no_prior,no_prior)):
                        family=mode if mode in ("connected","disconnected","uniform") else "connected"
                        observed=public_features(v,(None,None)) if mode=="without-previous" else pub
                        results[mode].append(probabilities(ctrl.params,family,observed,edge))
                    truth=np.full((2,8),-9,int)
                    for action in valid:
                        dx,dy=MOVES[action].value;q=e.position[0]+dx,e.position[1]+dy
                        for k,kind in enumerate("FR"):
                            truth[k,action]=e._lengths[kind][e.position]-e._lengths[kind][q]
                    meta.append([j,2,a,i,v.fuel_distance,v.repair_distance,v.fuel,v.health]);targets.append(truth)
                old=step(e,a)
        y=np.stack(targets);m=np.array(meta)
        predictions={k:np.stack(v) for k,v in results.items()}
        np.savez_compressed(HERE/(stage+"-direction.npz"),y=y,meta=m,**predictions)
        measurements={k:report(v,y,m) for k,v in predictions.items()};paired={}
        for t,s in enumerate("FR"):
            mask=y[:,t]!=-9;active=(y[:,t]==1).any(axis=1)&(mask.sum(axis=1)>1)
            choose=lambda p:np.where(mask,p[:,t,:,2]-.05*p[:,t,:,0],-99).argmax(axis=1)
            c=choose(predictions["connected"])
            for family in modes[1:]:
                b=choose(predictions[family]);idx=np.arange(len(m))
                h1=y[idx,t,c]==1;h2=y[idx,t,b]==1
                delta=(h1.astype(int)-h2.astype(int))*active
                bymap=[int(delta[m[:,0]==j].sum()) for j in range(100)]
                paired[family+"/"+s]=dict(gains=int((active&h1&~h2).sum()),losses=int((active&~h1&h2).sum()),
                          different=int((active&(c!=b)).sum()),map_delta=bymap)
        stage_results[stage]=dict(states=len(y),geometries=len(bank),metrics=measurements,pairs=paired,raw=sha(HERE/(stage+"-direction.npz")))
        print(stage,"direction",[(measurements["connected"][s+"/choice"]["correct"],measurements["disconnected"][s+"/choice"]["correct"]) for s in "FR"],flush=True)
    write(HERE/"fresh-direction.json",stage_results)
if __name__=="__main__":main()
