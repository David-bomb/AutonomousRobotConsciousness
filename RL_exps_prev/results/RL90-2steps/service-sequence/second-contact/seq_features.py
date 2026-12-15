"""All runtime features are computed from one stock view and the two previous actual readings."""
from functools import lru_cache
from pathlib import Path
import os
import sys
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/grid.py").is_file()),Path(os.getenv("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
CONTACT=DIP/"results/RL90-2steps/contact/contact-values"
sys.path[:0]=[str(CONTACT),str(DIP)]
import contact_policy as parent
import numpy as np
MOVES=parent.MOVES
@lru_cache(1)
def frozen_parent():return parent.load((CONTACT/"frozen.pt").read_bytes())
@lru_cache(2048)
def ordinary(v,pair):
    return parent.adjust(v,pair,parent.forward(frozen_parent().models,v,pair),frozen_parent().config) if parent.ancestor.margin.previous.active(v) else parent.reference(v,pair)
@lru_cache(4096)
def phase(v):
    cf,cr=parent.ancestor.margin.previous.coverage(v.memory)
    return int(cf>=9)+2*int(cr>=9)
@lru_cache(2048)
def public(v,pair):
    x,m,proof,w,near,order=parent.public(v,pair);base=ordinary(v,pair);own=int(base.argmax())
    cf,cr=parent.ancestor.margin.previous.coverage(v.memory);p=phase(v)
    fuel=v.fuel;health=2*v.health;df=v.fuel_distance;dr=v.repair_distance
    score=(base-base[own]).clip(-50,0);pool=score[m&(score>-49)];normalized=np.clip(score/max(.4,float(pool.std())), -5,0)
    ctx=[cf/9,cr/9,p==0,p==1,p==2,p==3,fuel/100,health/200,(fuel-df)/60,(health-dr)/80,
         fuel<20,health<25,df==0,dr==0,min(fuel,health)/75]
    a=np.column_stack([x,np.broadcast_to(ctx,(8,len(ctx))),normalized,(np.arange(8)==own),m,proof])
    return a.astype(np.float32),m,proof,base,p
def clear():
    for f in (ordinary,public,phase,parent.public,parent.ancestor.features,parent.ancestor.margin.observation,parent.ancestor.reference,
              parent.ancestor.margin.previous.baseline,parent.ancestor.margin.previous.inputs):f.cache_clear()
