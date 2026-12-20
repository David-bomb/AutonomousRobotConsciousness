"""M-27. Count assigned prefix actions in journeys used to construct later examples.
Do not equate the chosen journey with the policy decision made in a side corridor.
"""
from scope112 import *
import supplyproof112 as supply,sideorigin112 as attr,stock112 as stock
from collections import Counter
HERE=Path(__file__);OUT=X/'checks/prefix-origins'/digest(HERE)[:10]
def run(mode):
    require(mode in ('archive','live','inventory'),'scope')
    old=mode=='archive'
    source=supply.OUT/('archive'if old else 'actual')/'suffix';doc=read(source/'verified.json')
    require(doc['check']==digest(Path(supply.__file__))and doc['detail']['ordered']==digest(source/'groups.json'),'schedule')
    order=read(source/'groups.json')
    if old:best=attr.old()[0]
    else:
        pools=[stock.bundle(stock.INVENTORY,a)for a in 'AB']
        require(pools[0]==pools[1],'inventory mismatch');best=pools[0][0]['best']
    if mode=='inventory':side={};signed=None
    else:
        proof=attr.BASE/mode;summary=read(proof/'verified.json');signed=digest(proof/'verified.json')
        require(summary['code']==digest(Path(attr.__file__))and summary['by_task']==digest(proof/'issued.json') and
           summary['inventory']==sha(pack(best)),'exposures')
        side=read(proof/'issued.json')
    candidates={name_:{} for name_ in order};observed={}
    ref=read(X/'resolved.json')['registrations']
    for key,journeys in order.items():
        if old:
            data=supply.old_tape(key,ref[key])
        else:
            root=stock.FEED/'suffix';tag=key+'-'+str(ref[key]['cutoff'])
            sig,_,buf=supply.issued.paired_read(root,tag)
            require(sig['key']==read(source/(key+'.json'))['cuts'][str(ref[key]['cutoff'])]['boundary'],'supply')
            data=[json.loads(x)for x in buf.splitlines()]
        require(len(data)==len(journeys),'length')
        stats=Counter()
        for t,p in best.items():
            if p['source']!='online' or p['locator'][0]!=key:continue
            _,g,j=p['locator'];raw=data[g-1];w=raw['rides'][j];trip=journeys[g-1]
            require(1<=g<=len(data)and 0<=j<len(raw['rides'])and raw['group']==g and t==trip[0]==raw['task'],'group')
            require(w['success']and all(w[k]==v for k,v in p['record'].items()),'chosen route')
            n=trip[1];forced=n>0
            row=dict(task=t,group=g,index=j,steps=w['steps'],kind=raw['kind'],commands=sha(w['commands'].encode()),paid=n,chosen=w['steps']-n)
            stats.update(selected=1,preloaded=forced,supplied_commands=n)
            if t in side:
                s=side[t];i=s['step'];overlap=i<n
                require(s['locator']==p['locator']and s['journey']==sha(pack(p['record'])) and 0<=i,'label binding')
                hits=s['hits'];fields=dict(draws=hits,preloaded_hits=hits*forced,earlier_offset_hits=hits*overlap,assigned=1,assigned_with_prefix=forced)
                row.update(fields,offset=i,variant=s['labels'],winner=s['winner'],loser=s['loser'],
                           reference_action=int(w['commands'][i])if i<len(w['commands'])else None)
                stats.update(fields)
            candidates[key][t]=row
        observed[key]=stats;print(key,dict(stats))
    if old:
        require(sum(v['draws']for v in observed.values())==1816,'old exposures')
    save(OUT/(mode+'.json'),dict(code=digest(HERE),mode=mode,study=digest(source/'verified.json'),signed=signed,inventory=sha(pack(best)),
         evidence=candidates,observed=observed,
         caution='Offset is ordinal only. Earlier offsets need not be the same state or target. The new S38 decision is produced by its own policy counterfactual.'))
    print(name(OUT))
if __name__=='__main__':run(sys.argv[1])
