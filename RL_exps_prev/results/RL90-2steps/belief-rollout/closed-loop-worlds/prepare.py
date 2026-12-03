"""Offline extract ordinary observations; store physical outcomes in separate split files."""
import hashlib,json,time
from core import HERE,DIP,SURVEY,MOVES,Status,make_environment,pack,save
def main():
    src=DIP/'results/E-0016/sequence/spatial/large.jsonl'
    cases=[];labels={'train':[],'held':[]};parents=[]
    for i,line in enumerate(src.open(encoding='utf8')):
        if i>=1600:break
        r=json.loads(line);z=json.loads((SURVEY/'capacity-causal-data'/f'{i:05}.json').read_bytes())
        assert z['index']==i and z['geometry']==r['geometry']
        parents.append(dict(index=i,geometry=z['geometry'],status=z['parent']))
        if not z['branches']:continue
        base=json.loads((SURVEY/'router-trips'/(r['name']+'.0.json')).read_bytes())
        assert base['geometry']==r['geometry'] and base['outcome']==z['parent']
        aa=bytes.fromhex(base['actions']);e=make_environment(r);prev=(None,None)
        for j,b in enumerate(z['branches']):
            t=b['step']
            while e.steps<t:
                o=e.view;prev=(o.fuel_distance,o.repair_distance);e.step(MOVES[aa[e.steps]])
            assert e.steps==t and aa[t]==b['own'] and bytes.fromhex(b['actions'])[0]==b['action']
            key=f'{i:04}-{j}';g=r['geometry'];split='held' if i%7==0 else 'train'
            cases.append(dict(id=key,index=i,branch=j,geometry=g,step=t,split=split,obs=pack(e.view,prev),own=b['own'],alternative=b['action']))
            labels[split].append(dict(id=key,index=i,geometry=g,step=t,parent=z['parent'],alternative=b['outcome']))
    for split,data in labels.items():save(HERE/f'actual-{split}.json',data)
    save(HERE/'public.json',cases)
    save(HERE/'all-parent-outcomes.json',parents)
    y={r['id']:r for r in labels['train']}
    save(HERE/'ordinary-labelled-train.json',[dict(c,actual_parent=y[c['id']]['parent'],actual_alternative=y[c['id']]['alternative']) for c in cases if c['id'] in y])
    pilot=sorted((z for z in cases if z['split']=='train'),key=lambda z:hashlib.sha256(f'pilot{z["geometry"]}:{z["branch"]}'.encode()).hexdigest())[:32]
    save(HERE/'pilot-ids.json',[z['id'] for z in pilot])
    print('snapshots',len(cases),'pilot',len(pilot),'held',len(labels['held']),flush=True)
if __name__=='__main__':main()
