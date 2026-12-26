"""M-50. Verify the complete available logs of a single independent seed.
A completed log includes all and only the reservations first made by that process.
"""
from scope112 import *
import cutlist112
import guided112 as g,issuedcheck112 as ic
ENTRY=Path(__file__)
def seed_key(ctx):
    seed=ctx['key'].split('-')[-1]
    require(seed in ('96101','96102')and ctx['key']=='seedguard112-one-roots-'+seed,'worker key')
    return seed
def names(seed):
    return [name(ic.ct.ROOTS/seed/'A'/t/g.owner.EARLY)for t in ('low5','normal5','B12')]
def read_all(ctx,active=None):
    seed=seed_key(ctx);order=names(seed)
    require(set(order)==ctx['targets'],'seed destinations')
    logs=[];owners={};places={};hashes={};finished=False
    for p in sorted(ic.ct.ROOTS.iterdir()):
        if not (p.name.startswith(seed+'-')and p.suffix=='.log'):continue
        require(re.fullmatch(seed+r'-\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d\.log',p.name)and g.owner.present(p),'unexpected log')
        if active is not None and p==active:continue
        data=p.read_bytes()
        require(bool(data)and data.endswith(b'\n'),'empty or truncated prior log')
        hashes[name(p)]=sha(data)
        process_finished=False;claimed={}
        for raw in data.splitlines():
            if b'OWNER50'in raw:
                require(raw.startswith(b'OWNER50 ')and not process_finished and not finished,'out of order owner')
                rec=json.loads(raw[8:]);token,=rec['claims']
                require(len(owners)<len(order) and token==order[len(owners)] and token not in owners,'duplicate or out of order')
                require(raw==b'OWNER50 '+pack(g.owner.document(D/token,rec['request'],ctx))and
                    rec['request']['folder']==name((D/token).parent),'foreign worker')
                owners[token]=rec;places[token]=p;claimed.update(rec['claims'])
            elif b'INTENTS45'in raw:
                want=dict(authority=ctx['authority'],key=ctx['key'],claims=claimed)
                require(not process_finished and raw==b'INTENTS45 '+pack(want) and len(owners)==len(order),'wrong worker report')
                logs.append((p,want))
                process_finished=True;finished=True
        require(digest(p)==hashes[name(p)],'log changed')
    return dict(records=logs,owners=owners,where=places,sources=hashes)
def confirm(mode,sets,snapshot):
    require(mode=='roots'and len(sets)==3 and set(snapshot)=={'96101','96102'},'cohort')
    seen=set()
    for ctx,entries,ready,external in sets:
        if ctx['key']=='seedguard112-measure-roots':continue
        seed=seed_key(ctx)
        current=read_all(ctx)
        require(seed not in seen and current==snapshot[seed] and entries==current['records']and external==current['where']
                and set(current['owners'])==set(ready)==ctx['targets'],'incomplete or changed worker log')
        seen.add(seed)
    require(seen==set(snapshot),'cohort mismatch')
    return ic.confirm(mode,sets)
