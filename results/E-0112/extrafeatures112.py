"""H-21 and X23. Every policy input of the extra material and every issued size exposure."""
from scope112 import *
import numpy as np,zlib
from collections import Counter
import cornerproof112 as motion,quartetuse112 as ledger,reissue112 as reader
HERE=Path(__file__);BASE=X/'checks/expanded-features'/digest(HERE)[:10];SIZES=X/'extensions/size'
def features(k):
    root=X/'extensions'/k;s=ledger.verified(root)['detail'];require(s['gate'],'unqualified')
    book=motion.material(root);n=book['n'];physical=motion.physics
    extra=json.loads(zlib.decompress(motion.twin(root,'sources.z',s['inputs']).read_bytes()))
    if k=='size':
        rows={r['task_id']:r for r in physical.curriculum()['family']['native']}
        pairs={t:(rows[t],r['native'])for t,r in extra.items()}
        reference=motion.material(X/'expansion')
        require(extra==reference['wins']and book['ids']==reference['order'],'additions')
    else:
        pairs={}
        for family in extra.values():
            for sample in family.values():
                for v in sample['extra']:
                    t=v['task']['task_id']
                    require(t not in pairs,'duplicate')
                    pairs[t]=(v['task'],v['record'])
        require(book['ids']==sorted(pairs),'goal order')
    counts=Counter();seen=[];ptr=0
    for j,c in enumerate(book['shards']):
        f=motion.twin(root,'part/'+format(j,'04d')+'.npz',c['file'])
        with np.load(f,allow_pickle=False)as z:data={k:z[k]for k in z.files}
        require(c['offset']==ptr and len(data['action'])==c['n']and set(data)=={'local','geometry','packed_grid','action','reward'},'input layout')
        ix=0
        for t in c['keys']:
            r,record=pairs[t];g=physical.Arena(r)
            d=g.distance();h=g.least(d)
            sums=physical.audit(g,record,(d,h));require(sums['success']==1 and book['lengths'][len(seen)]==sums['steps'],'training label')
            require(r['family']==book['families'][len(seen)] and book['ids'][len(seen)]==t,'position')
            counts.update(sums);seen.append(t)
            seq,_,_=motion.arrays(g,record,[motion.wave(g,service)for service in 'FR'])
            ix=motion.oriented(data,seq,ix,record,0,'extra',[],[])
        require(ix==c['n'],'complete shard');ptr+=ix
    require(seen==book['ids'] and len(pairs)==len(seen) and n==8*counts['steps']==ptr,'exhaustive')
    row=dict(check=digest(HERE),encoding=digest(motion.HERE),verified=digest(root/'verified.json'),summary=counts,
       bank=sha(pack(book)),shards=len(book['shards']),rows=n,maps=len(pairs))
    save(BASE/(k+'.json'),row);print(name(BASE),k,n,dict(counts),flush=True)
def exposure():
    record=read(BASE/'size.json');require(record['verified']==digest(SIZES/'verified.json') and
       record['encoding']==digest(motion.HERE)and record['check']==digest(HERE),'source audit')
    meta=motion.material(SIZES);scope=ledger.verified(SIZES)['detail']['cohorts']
    sig,base,address=ledger.axis(X/'experience','native')
    require(len(base)==scope['base'] and len(meta['ids'])==scope['added'],'native tasks')
    reports={}
    for k,n in scope['authorized'].items():
        root=X/'preparations'/k;plan=ledger.verified(root)
        file=ledger.DRAWS/(k+'.json');v=read(file)
        require(plan['registration']==v['registration'] and v['check']==digest(X/'drawproof112.py'),'unverified sampler')
        require(v['inputs']==[sig,record['bank'],k]and n==v['sizes']['extra'],'bank')
        ids=[t[0]for t in base]+meta['ids'][:n]
        require(len(set(ids))==len(ids)and sha(pack(meta['ids'][:n]))==scope['prefixes'][k],'task order')
        extra=np.repeat(np.arange(8*n),np.repeat(meta['lengths'][:n],8))+8*len(base)
        pool=np.concatenate([address,extra]);counts=np.zeros((len(ids),8),dtype='<i8');cuts={}
        for tag,item in sorted(v['batches'].items(),key=lambda x:x[1]['end']):
            r,m,buf=reader.paired_read(root,tag)
            require(r['key']==item['key'] and m['identity']['inputs']==v['inputs'],'shuffle receipt')
            indices=np.asarray([json.loads(z)['indices'] for z in buf.splitlines()],dtype='<i8')
            require(indices.shape==(item['end']-item['begin'],96) and sha(indices.tobytes())==item['manifest'] and
                0<=indices.min()<=indices.max()<len(pool),'ordered indices')
            taken=pool[indices];counts+=np.bincount(taken.ravel(),minlength=len(ids)*8).reshape(-1,8)
            cuts[tag]=dict(exposures=int(counts.sum()),added=int(counts[len(base):].sum()),base=int(counts[:len(base)].sum()),
                maps=int((counts.sum(1)>0).sum()),directions=int((counts>0).sum()),all_orientations=int((counts.min(1)>0).sum()),
                least=int(counts.min()),max=int(counts.max()))
        require(counts.sum()==96*8192 and counts[len(base):].sum()>0,'budget')
        reports[k]=dict(donor=digest(file),size=len(ids),items=save(BASE/(k+'.json'),dict(zip(ids,counts.tolist()))),ledger=cuts)
        print(k,cuts[k+'-8192'],flush=True)
    save(BASE/'issued.json',dict(validator=digest(HERE),size=digest(BASE/'size.json'),models=reports,
        external=scope['historical_external_gate'],meaning='Actual sample exposure by task and orientation. No implication about each row gradient.'))
if __name__=='__main__':
    if sys.argv[1]=='issue':exposure()
    else:
        for k in ('size','goals'):features(k)
