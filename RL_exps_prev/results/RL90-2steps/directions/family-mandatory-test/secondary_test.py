"""Independent application of the locked rule to the 400 excluded source starts from the previous package."""
import argparse,json
from collections import defaultdict
import numpy as np
from register_test import HERE,DIP,PARENT,lines,digest,save
from ride_test import env,MOVES,clone,episode
from mandatory_policy import eligible,action,scores
from assess_test import summ
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['register','run','sum']);ap.add_argument('--offset',type=int,default=0);ap.add_argument('--stride',type=int,default=1);a=ap.parse_args();source=DIP/'results/E-0016/sequence/spatial/large.jsonl';known=PARENT/'source-starts.jsonl';ledger=lines(known);out=HERE/'runs-secondary';out.mkdir(exist_ok=True);k=json.loads((HERE/'freeze.json').read_bytes())['preset'];arms={n:(n,k) for n in ('proof','ordinary','family')}
    if a.stage=='register':
        fresh={z['geometry'] for b in ('pick','first','second') for z in lines(HERE/(b+'-maps.jsonl'))};assert not fresh&{r['geometry'] for r in ledger};save(HERE/'secondary-registration.json',dict(source=digest(source),baseline=digest(known),original_registration=digest(PARENT/'source-starts-registration.json'),freeze=digest(HERE/'freeze.json'),n=len(ledger),purpose='Secondary natural starts after lock. Earlier parent and old family results are known. This series does not select an intervention.'));return
    if a.stage=='sum':
        rr=[json.loads((out/f'{i:03}.json').read_bytes()) for i in range(len(ledger))];p=HERE/'secondary-routes.jsonl';p.write_text(''.join(json.dumps(z,separators=(',',':'))+'\n' for z in rr),encoding='utf8',newline='\n');ss={n:summ(rr,n) for n in rr[0]['trips']};save(HERE/'secondary-summary.json',dict(source=digest(p),arms=ss));print('source400',[(n,z['success']) for n,z in ss.items()],flush=True);return
    maps=lines(source);registration=json.loads((HERE/'secondary-registration.json').read_bytes());assert registration['freeze']==digest(HERE/'freeze.json');eye=np.eye(8)
    for i in range(a.offset,len(ledger),a.stride):
        path=out/f'{i:03}.json'
        if path.exists():continue
        l=ledger[i];r=maps[l['index']];assert r['geometry']==l['geometry'];base=l['trips']['parent'];aa=bytes.fromhex(base['actions']);e=env(r);h=(None,None);remaining=dict(arms);branches=[]
        for t,b in enumerate(aa):
            if not remaining:break
            v=e.view
            if eligible(v):
                group=defaultdict(dict);flagged=[n for n,(arm,key) in remaining.items() if action(arm,key,v,h,eye[b])!=b]
                if flagged:
                    q=scores(v,h);assert int(q.argmax())==b
                    for n in flagged:
                        arm,key=remaining[n];new=action(arm,key,v,h,q);assert new!=b;group[new][n]=remaining.pop(n)
                    for new,subset in group.items():
                        c=clone(e);c.step(MOVES[new]);branches.append((t,new,c,(v.fuel_distance,v.repair_distance),[t,b,new,v.fuel,v.fuel_distance,v.health,v.repair_distance],subset))
            h=v.fuel_distance,v.repair_distance;e.step(MOVES[b])
        trips={'parent':base,'previous':l['trips']['family'],**{n:base for n in remaining}}
        for t,new,c,h,edit,subset in branches:
            for n,z in episode(r,subset,c,h).items():
                z['actions']=(aa[:t]+bytes([new])).hex()+z['actions'];z['length']+=t+1;z['changes']=[edit,*[[s[0]+t+1,*s[1:]] for s in z['changes']]];trips[n]=z
        tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(dict(index=i,source_index=l['index'],geometry=r['geometry'],tier=r['tier'],trips=trips),separators=(',',':')));tmp.replace(path)
        if i%50 in (0,1):print('secondary',i,flush=True)
if __name__=='__main__':main()
