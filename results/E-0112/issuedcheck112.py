"""M-50. Require both the authorization and actual completed publications.
The original claim verifier reads the command records plus any independently recovered assignments.
"""
from scope112 import *
import cutlist112
import guided112 as g,claimtrack112 as ct
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/assigned-evidence'/digest(ENTRY)[:10]
def reconcile(ctx,entries,ready):
    seen,sources=g.reports(ctx,entries)
    require(set(ready)==ctx['targets'],'incomplete set')
    add=g.owner.merge(ctx,seen)
    union=dict(seen)
    for p,r in add.items():
        require(r==read(p)and not set(r['claims'])&set(union),'bad supplemental proof')
        union.update(r['claims'])
    require(union==ready and not g.owner.merge(ctx,union),'lost or duplicated reservation')
    return dict(commands=sources,reported=seen,restored={name(p):digest(p)for p in add},claims=union),list(add.items())
def verify_external(ctx,paths):
    child=ctx['key'].startswith('seedguard112-one-roots-')
    if child:
        seed=ctx['key'].split('-')[-1]
        require(seed in ('96101','96102'),'child identity')
        found={}
        for log in sorted(ct.ROOTS.iterdir()):
            if not(log.name.startswith(seed+'-')and log.suffix=='.log'):continue
            require(g.owner.present(log),'lost log')
            for line in log.read_bytes().splitlines():
                if not line.startswith(b'OWNER50'):continue
                require(line.startswith(b'OWNER50 '),'damaged ownership')
                item=json.loads(line[8:]);token,=item['claims']
                require(token in paths and token not in found and paths[token]==log,'unexpected log')
                require(line==b'OWNER50 '+g.owner.witness(D/token).read_bytes()and item==read(g.owner.witness(D/token)),'foreign event')
                found[token]=log
        require(found==paths,'unconfirmed child')
    else:
        for token,p in paths.items():
            require(p==g.booking(D/token) and g.owner.present(p)and digest(p)==digest(g.owner.witness(D/token)),'external evidence')
def confirm(mode,sets):
    """sets = [(context, external reports, prepared local claims, outside witness paths)]."""
    label,want=ct.expected(mode)
    groups={};allclaims={};rows=[];supplemental=False
    for ctx,entries,ready,outside in sets:
        key=ctx['key']
        require(ctx['authority']==ct.runner.validate() and key not in groups and not(set(allclaims)&ctx['targets']),'mixed claims')
        evidence,add=reconcile(ctx,entries,ready)
        if not key.startswith('seedguard112-one-roots-'):
            require(entries==list(g.archived(ctx)),'command list changed')
        supplemental=supplemental or bool(add)
        require(set(outside)==ctx['targets'],'outside coverage')
        verify_external(ctx,outside)
        evidence.update(guard=ctx['guard'],external={f:[name(p),digest(p)]for f,p in outside.items()})
        groups[key]=evidence
        allclaims.update(ready)
        rows+=entries+add
    require(set(allclaims)==want,'signed target disagreement')
    if mode=='roots':
        branch='seedguard112-branch-roots'
        history=list(g.archived(dict(key=branch)))
        require(history and all(not row['claims']and row['authority']==ct.runner.validate()and row['key']==branch for p,row in history),'unknown launch')
        rows+=history
    verification={k:ct.publication(k,v)for k,v in allclaims.items()}
    def verified_entries(k,t):
        require((k,t)==(mode,label),'mode drift')
        yield from rows
    if supplemental:
        where=BASE/'recovered'
        with patch.object(ct,'candidates',verified_entries),patch.object(ct,'BASE',where):
            proof=ct.verify(mode)
    else:
        where=ct.BASE
        def canonical(records):
            return sorted((name(p),sha(pack(x)))for p,x in records)
        require(canonical(ct.candidates(mode,label))==canonical(rows),'different original ledger')
        proof=ct.verify(mode)
    require(proof['claims']==verification,'receipt changed')
    payload=dict(groups=groups,verifier=digest(ct.ENTRY),declaration=digest(where/(mode+'.json')),supplemental=supplemental,location=name(where),
                 count=len(verification),source=digest(ENTRY),kernel=digest(g.ENTRY))
    print(mode,'durable',len(verification),save(BASE/(mode+'.json'),payload),flush=True)
    return rows
