"""Close physical continuations after one move, fixed horizons or first arrival at a service."""
import json
from banks import HERE,save
from common import Status,prefix,advance,clone,parent_action
from collect import Teacher
from trials import maps,summary

def evaluate(item):
    r=maps(item['split'])[item['index']];e,h=prefix(r,bytes.fromhex(item['prefix']));initial=e.steps
    tt=Teacher(e.level);given=bytes.fromhex(item['expected']);known={};q=clone(e);ph=h
    for a in given:known[q.view,ph]=a;ph=advance(q,a)
    def choose(q,ph):
        k=(q.view,ph)
        if k not in known:known[k]=parent_action(*k)
        return known[k]
    arms={'one':1,'eight':8,'twentyfour':24,'service':None,'complete':None};active=dict(arms);runs={'parent':dict(actions=given.hex(),outcome=item['outcome'],edits=[])}
    ph=h;history=bytearray();edits=[];hand={};service=e.refuels+e.repairs
    while e.status is Status.RUNNING and active:
        base=choose(e,ph);cost=tt.scores(e);best=cost.min();assert best<10**8
        a=base if cost[base]==best else int(cost.argmin())
        if a!=base:edits.append([e.steps,base,a])
        ph=advance(e,a);history.append(a)
        for name,cap in list(active.items()):
            if e.status is not Status.RUNNING or len(history)==cap or (name=='service' and e.refuels+e.repairs>service):
                hand[name]=(clone(e),ph,bytes(history),edits.copy());del active[name]
    for name,(q,qh,aa,ee) in hand.items():
        n=len(aa);tail=bytearray(aa)
        while q.status is Status.RUNNING:
            a=choose(q,qh);qh=advance(q,a);tail.append(a)
        runs[name]=dict(outcome=q.status.name,actions=tail.hex(),edits=ee,teacher_steps=n)
    row={k:item[k] for k in ('geometry','split','index','prefix','step','group')};row['runs']=runs;return row

def main():
    selected=json.loads((HERE/'advanced-anchors.json').read_bytes());seen=set();unique=[]
    for r in selected:
        if r['group']=='natural_loss' and r['geometry'] not in seen:
            siblings=[s for s in selected if s['geometry']==r['geometry']];unique.append(max(siblings,key=lambda s:s['step']));seen.add(r['geometry'])
    unique.extend([r for r in selected if r['group']=='natural_success'][:len(unique)])
    dst=HERE/'teacher-options.jsonl';done=[] if not dst.exists() else list(map(json.loads,dst.read_bytes().splitlines()));seen={r['geometry'] for r in done}
    with dst.open('a',encoding='utf8') as f:
        for r in unique:
            if r['geometry'] in seen:continue
            z=evaluate(r);f.write(json.dumps(z,separators=(',',':'))+'\n');f.flush();done.append(z)
    save(HERE/'teacher-options.summary.json',summary(done));print(len(done),[(k,v['all']['success']) for k,v in summary(done).items()],flush=True)

if __name__=='__main__':main()
