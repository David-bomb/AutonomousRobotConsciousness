"""M-23. Audit every emitted student release, including those outside the direct weight chain."""
from scope112 import *
import cutlist112
import chainbook112 as book
from pathlib import Path
HERE=Path(__file__)
OUT=X/'checks/student-links'/digest(HERE)[:10]
EXPECTED={'S37':[128],'H29':[32,128,512,2048],'prior':[32,128,512],'chosen':[32,128],
          'H33':[4096,16384,65536,131072],'S38':[16,64,128,512,2048]}
def audit():
    book.loader.torch.set_num_threads(1)
    first=book.OUT/'S38.json'
    actors=read(first)['actors'];results={}
    for k,budgets in EXPECTED.items():
        p=X/'students'/k;data=read(p/'verified.json');sig=digest(p/'registration.json');spec=read(p/'registration.json')['spec']
        require(data['key']==spec['key']==k and data['registration']==sig and 'protocol' not in data,'registration '+k)
        sites=[v['budget'] if isinstance(v,dict) else v for v in spec['sites']]
        require(sites==budgets,'sites '+k)
        tags=sorted(data['outcomes'],key=lambda t:int(t.rsplit('-',1)[1]))
        require([int(t.rsplit('-',1)[1]) for t in tags]==budgets,'incomplete series')
        for side in 'AB':
            require(digest(p/side/'done.json')==digest(p/'verified.json'),'terminal '+side)
            require({f.parent.name for f in (p/side).glob('*/contract.json')}==set(tags),'extra or missing contracts')
        donor={'S38':'S37','H33':'H29'}.get(k,'R34')
        start=parent=actors[donor]['key'];records=[]
        for t,b in zip(tags,budgets,strict=True):
            r=book.generation(p,t,sig,parent)
            require(r['budget']==b and r['unit']==('groups' if k=='H33' else 'updates'),'budget '+t)
            key=data['outcomes'][t]['semantic' if k=='H33' else 'key']
            require(r['key']==key,'mismatch '+t)
            if k in actors and actors[k]['budget']==b:require(actors[k]['key']==key and actors[k]['origin']==start,'handoff '+k)
            records.append({a:r[a]for a in ('tag','budget','key','weights','parent','contract','state','content','signatures')})
            parent=key
        results[k]=dict(donor=donor,initial=start,registration=sig,terminal=digest(p/'verified.json'),releases=records)
    require(results['S38']['initial']==results['S37']['releases'][0]['key'] and
            results['H33']['initial']==results['H29']['releases'][-1]['key'],'wrong selection')
    total=sum(len(a['releases'])for a in results.values())
    print(name(OUT),save(OUT/'verified.json',dict(versions={name(p):digest(p) for p in (HERE,Path(book.__file__),Path(book.loader.__file__),first)},
        branches=results,n=total,states=2*total,scope='Release identities and parent budgets. No new runs or inference.')),total)
if __name__=='__main__':audit()
