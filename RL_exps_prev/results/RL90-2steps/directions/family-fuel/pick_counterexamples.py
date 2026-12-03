"""Explain the first physical disagreement on calibration, including failed broader thresholds."""
from collections import Counter,defaultdict
from banks import HERE,lines,save
from physical import env,MOVES
from maze.grid import destination,wave
def main():
    maps=lines(HERE/'pick-maps.jsonl');rows=lines(HERE/'pick-routes.jsonl');counts=defaultdict(Counter);examples=[]
    for m,r in zip(maps,rows):
        parent=r['trips']['parent'];full=bytes.fromhex(parent['actions']);by=defaultdict(list)
        for n,d in r['trips'].items():
            if not d['changes']:continue
            by[d['changes'][0][0]].append((n,d))
        if not by:continue
        e=env(m);goal={p:k for p,k,_ in wave(e.level.grid,[e.level.goal])}
        for s,b in enumerate(full):
            for name,d in by.get(s,[]):
                change=d['changes'][0];assert change[1]==b;actions=[b,change[2]];fgrad=[e._lengths['F'][destination(e.level.grid,e.position,MOVES[a])]-e.view.fuel_distance for a in actions];case='saved' if d['outcome']=='SUCCESS' and parent['outcome']!='SUCCESS' else 'lost' if d['outcome']!='SUCCESS' and parent['outcome']=='SUCCESS' else 'same';key=name+'/'+case;kind='base '+str(fgrad[0])+' alternative '+str(fgrad[1]);counts[key][kind]+=1
                if case!='same' and name.endswith(('narrow','exact','broad')):examples.append(dict(arm=name,case=case,index=r['index'],geometry=r['geometry'],tier=r['tier'],step=s,position=e.position,fuel=e.fuel,health=e.health,sensor_F=e.view.fuel_distance,sensor_R=e.view.repair_distance,true_B=goal[e.position],true_F_step=fgrad,actions=actions,parent_outcome=parent['outcome'],alternative_outcome=d['outcome']))
            if s>=max(by):break
            e.step(MOVES[b])
    save(HERE/'pick-counterexamples.json',dict(counts={k:dict(v) for k,v in counts.items()},examples=examples));print('first fork',[(k,dict(c)) for k,c in counts.items() if k.startswith(('ordinary-narrow','family-exact'))],flush=True)
if __name__=='__main__':main()
