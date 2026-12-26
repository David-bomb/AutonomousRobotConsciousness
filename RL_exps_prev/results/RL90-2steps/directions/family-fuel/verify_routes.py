"""Independent physical replay of every logged held start and first changed move."""
import argparse,json
from collections import Counter
from banks import HERE,lines,save,digest
from physical import env,MOVES,Status
from maze.grid import destination

def replay(r,d,base=None,start=None):
    e=env(r) if start is None else start;aa=bytes.fromhex(d['actions']);watch={j[0]:j for j in d['changes']};ev=[];first=None
    for i,a in enumerate(aa):
        v=e.view
        if i in watch:
            z=watch[i];assert [z[2],*z[3:]]==[a,v.fuel,v.fuel_distance,v.health,v.repair_distance];alts=[]
            for b in (z[1],z[2]):
                target=destination(e.level.grid,e.position,MOVES[b]);alts.append(None if target is None else int(e._lengths['F'][target]-v.fuel_distance))
            ev.append([i,*alts]);
            if first is None:first=dict(step=i,position=v.position,window=v.window,memory=v.memory,goal_delta=[v.dx,v.dy],stocks=[v.fuel,v.health],readings=[v.fuel_distance,v.repair_distance],base=z[1],new=a,distance_changes=alts)
        e.step(MOVES[a])
    assert (len(aa),e.fuel,e.health,e.refuels,e.repairs,e.status.name)==tuple(d[k] for k in ('length','fuel','health','refuels','repairs','outcome'));assert e.status!=Status.RUNNING
    if base is not None:
        ref=bytes.fromhex(base['actions']);at=next((i for i,(x,y) in enumerate(zip(ref,aa)) if x!=y),None);assert at==(None if not ev else ev[0][0]);assert at is not None or ref==aa
    return first,ev
def main():
    a=argparse.ArgumentParser();a.add_argument('bank',choices=['pick','first','second']);bank=a.parse_args().bank;f=json.loads((HERE/'freeze.json').read_bytes());arms=['parent',*[x+'-'+f['preset'] for x in ('ordinary','family')]];rr=lines(HERE/(bank+'-maps.jsonl'));src=HERE/('pick-routes.jsonl' if bank=='pick' else 'held-'+bank+'.jsonl');data=lines(src);tot=Counter();turn=Counter();examples=[]
    for i,(row,pack) in enumerate(zip(rr,data)):
        for name in arms:
            d=pack['trips'][name];base=pack['trips']['parent'];first,edits=replay(row,d,None if name=='parent' else base);tot[name]+=1
            for _,old,new in edits:turn[f'{name} / {old} -> {new}']+=1
            if first is not None:
                examples.append(dict(index=i,geometry=row['geometry'],tier=row['tier'],family=row['family'],arm=name,baseline=base['outcome'],candidate=d['outcome'],actions_changed=len(edits),first=first))
    save(HERE/(bank+'-witnesses.json'),examples);save(HERE/(bank+'-audit.json'),dict(source=digest(src),audited=dict(tot),edit_fuel_changes=dict(turn),witnesses=digest(HERE/(bank+'-witnesses.json'))));print(bank,'replayed',tot,'changed',len(examples),flush=True)
if __name__=='__main__':main()
