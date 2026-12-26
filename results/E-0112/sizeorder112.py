"""H-21. Recover exact frequencies and semantic changes at matched training positions."""
from scope112 import *
import numpy as np,zlib
import quartetuse112 as q,reissue112 as reader
HERE=Path(__file__);BASE=X/'checks/presentation-size'/digest(HERE)[:10]
def run():
    sig,items,code=q.axis(X/'experience','native')
    home=X/'extensions/size'
    v=q.verified(home);sizes=v['detail']['cohorts']
    for side in 'AB':require(digest(home/side/'data.z')==v['encoded'],'block')
    extra=json.loads(zlib.decompress((home/'A/data.z').read_bytes()))
    ids=[u[0]for u in items]+extra['ids'];family=[u[2]for u in items]+extra['families']
    names=sorted(set(family));families=np.array([names.index(t)for t in family])
    require(len(ids)==len(set(ids))==sizes['base']+sizes['added'] and len(names)==10,'identity')
    code=np.r_[code,np.repeat(np.arange(len(items)*8,len(ids)*8),np.repeat(extra['lengths'],8))]
    plans={'W1':0,'elite-cold':0,**sizes['authorized']};records={};draws={};init={}
    for k,n in plans.items():
        path=q.DRAWS/(k+'.json');p=read(path);r=X/('cross'if k=='W1'else'preparations')/k
        require(p['check']==digest(X/'drawproof112.py') and p['registration']==digest(r/'registration.json')and
            p['inputs'][0]==sig and q.verified(r)['registration']==p['registration'],'receipt')
        spec=read(r/'registration.json')['spec']
        require((spec['seed'],spec['batch'],spec['rate'])==(95002,96,.0001),'training conditions')
        parts=[]
        for tag,item in sorted(p['batches'].items(),key=lambda z:z[1]['end']):
            sync,m,buf=reader.paired_read(r,tag)
            require(sync['key']==item['key'] and m['identity']['inputs']==p['inputs'],'input')
            if not parts:init[k]=m['identity']['initial']
            x=np.array([json.loads(z)['indices'] for z in buf.splitlines()],dtype='<i8')
            require(sha(x.tobytes())==item['manifest'],'index order')
            parts.append(x)
        ix=np.concatenate(parts);count=len(items)+n;require(ix.shape==(8192,96) and ix.min()>=0 and ix.max()<len(code),'draw')
        indices=code[ix];hits=np.bincount(indices.ravel(),minlength=count*8).reshape(count,8)
        require(hits.min()>0,'missing orientation')
        cond=families[indices//8];summary={}
        for i,name0 in enumerate(names):
            matched=hits[families[:count]==i]
            summary[name0]=dict(maps=len(matched),hits=int(matched.sum()),minimum=int(matched.min()),maximum=int(matched.max()),
                per_map=float(matched.sum()/len(matched)),per_orientation=float(matched.mean()))
        records[k]=dict(donor=digest(path),initial=init[k],tasks=count,rows=ix.size,counts=summary,
            composition=save(BASE/(k+'.json'),dict(zip(ids[:count],hits.tolist()))),
            family_sequence=sha(cond.astype('<i8').tobytes()),initial_extra=int(hits[len(items):len(items)+72].sum()),
            last_extra=int(hits[len(items)+72:].sum()))
        draws[k]=(ix,indices//8,indices%8,cond)
    require(init['W1']==init['elite-size-500']==init['elite-size-573']!=init['elite-cold'],'controls')
    contrasts={}
    for a,b in [('W1','elite-cold'),('W1','elite-size-500'),('elite-size-500','elite-size-573'),('W1','elite-size-573')]:
        changes={}
        for k,x,y in zip(('sample','task','orientation','family'),draws[a],draws[b],strict=True):
            flags=x!=y
            changes[k]=dict(count=int(flags.sum()),batches=int(flags.any(axis=1).sum()),
                first=(np.argwhere(flags)[0]+1).tolist()if np.any(flags)else None)
        require(not changes['sample']['count'] if b=='elite-cold' else changes['sample']['count']>0,'treatment')
        contrasts[a+'--'+b]=changes
        print(a,b,{k:v['count']for k,v in changes.items()})
    save(BASE/'verified.json',dict(validator=digest(HERE),comparisons=contrasts,observed=records,
        scope='Rows are from nested ordered task prefixes. Addresses comparable across sizes. Frequency by family, no gradient implication.'))
    print(name(BASE))
if __name__=='__main__':run()
