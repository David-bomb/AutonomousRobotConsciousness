"""M-11/H-04. Independent grid, fuel, length, reward and service counts from frozen training commands.
No network call, simulator step, or additional rollout. Verify the entire repeated tail even when the actor cached a cycle.
"""
from scope112 import *
import cutlist112
import walkproof112 as rules
import lengths112
import forkpanel112 as forks
import reencode112 as rows
import fillwins112 as finish
import numpy as np, zlib
from collections import Counter
ENTRY=Path(__file__);BASE=X/'checks/fork-dynamics'/digest(ENTRY)[:10]

def get(k,hist):
    root=forks.fork_root(k,hist);v=read(root/'verified.json')
    require(v['registration']==digest(root/'registration.json'),'registration')
    arms=['hist'] if hist else ['A','B']
    if hist:
        require(digest(root/'data.z')==v['data'],'historical')
        doc=finish.oldfile(root/'data.z')
    else:
        pairs=[rows.bundle(root,s)for s in arms]
        require(pairs[0]==pairs[1] and pairs[0][1]==v,'new pair')
        doc=pairs[0][0]
    z,tapes,info=rows.canonical(k,arms[0])
    require(info==doc['panel']and v['detail']['signature']==sha(pack(doc['blocks'])) and
            len(doc['blocks'])==960 and v['detail']['target_file']==doc['targets'],'metadata')
    files=[root/s/'targets.npz'for s in arms]
    require(all(digest(p)==doc['targets']for p in files),'targets')
    with np.load(files[0],allow_pickle=False)as f:
        labels=f['raw'];mask=f['mask']
        require(np.array_equal(mask,forks.mask_for(k,z)) and not labels[~mask].any(),'observation mask')
    starts=np.flatnonzero(z['step'].numpy()==0);ends=np.r_[starts[1:],len(mask)]
    require(len(starts)==960 and starts[0]==0 and starts[-1]<len(mask),'starts')
    return root,arms,doc,tapes,np.c_[starts,ends].tolist(),mask,labels

def measure(k,mode):
    closed=mode.startswith('completion-')
    panel=mode.split('-')[-1];hist=panel=='hist'
    require(panel in ('live','hist')and (not closed or k=='A47')and k in ('A47','S47','W48','continuations'),'mode')
    root,arms,doc,tapes,spans,mask,labels=get(k,hist)
    dest=BASE/mode/k
    inputs=[ENTRY,Path(cutlist112.__file__),Path(rules.__file__),Path(lengths112.__file__),Path(forks.__file__),Path(rows.__file__),
        Path(finish.__file__),root/'verified.json',root/'registration.json',rules.CHECK/'verified.json',X/'layout/verified.json']
    maps=rules.curriculum()['family']['native']
    require(sha(pack(maps))==doc['panel']['inputs'],'training maps')
    d=read(rules.CHECK/'verified.json');require(d['delta']==0 and d['identity']==digest(rules.CHECK/'ids.json')and
            d['lengths']==digest(rules.CHECK/'lengths.json'),'minimum lengths')
    index=read(rules.CHECK/'ids.json');dist=read(rules.CHECK/'lengths.json')
    closure=None
    if closed:
        home=finish.folded(panel);bound=digest(home/'registration.json');closure={}
        for i in range(2):
            f=home/('part-'+str(i)+'.json');inputs.extend([f,home/'registration.json'])
            certificate=read(f)
            require(certificate['registration']==bound and not (set(closure)&set(certificate['rows'])),'part')
            closure.update(certificate['rows'])
        require(sorted(map(int,closure))==read(home/'registration.json')['spec']['selection'],'missing')
    reg=rows.pin(dest,dict(source=mode,stage=k,rule='Independent grid check of signed command streams; one calculation per identical A/B payload.',
          arms=arms,identity=doc['panel']['inputs']),inputs)
    totals=Counter();original=Counter();extras=Counter();longest=[];part={}
    for i,(r,t,span) in enumerate(zip(maps,tapes,spans,strict=True)):
        if closed and str(i)not in closure:continue
        g=rules.Arena(r);key=index[r['task_id']];dists=dist[key]
        require(rules.geometry(r)==key,'geometry')
        l,h=span;source=mask[l:h]
        original.update(rules.audit(g,t,dists))
        if closed:
            f=finish.file_for(home,i)
            require(digest(f)==closure[str(i)],'completion files')
            allowed=np.ones((h-l,8),dtype=bool)
            allowed[np.arange(h-l),list(map(int,t['commands'][:h-l]))]=False
            traces,facts=finish.verify(read(f),bound,i,allowed,t)
            label=closure[str(i)]
        else:
            label=doc['blocks'][str(i)]
            paths=[root/s/'rides'/(str(i)+'.json')for s in arms]
            require(all(digest(p)==label and read(p)['hash']==digest(p.with_suffix('.z'))for p in paths),'aligned files')
            traces,facts=finish.oldfile(paths[0].with_suffix('.z'))
            require([v[:2]for v in traces]==np.argwhere(source).tolist(),'mask order')
        current=Counter();common=0
        for j,a,v in traces:
            require(v['commands'].startswith(t['commands'][:j]+str(a))and int(t['commands'][j])!=a,'fork')
            if not closed or not t['success']:require(np.float32(v['actual_return'])==labels[l+j,a],'wrong label')
            current.update(rules.audit(g,v,dists));common+=j
            if len(longest)<10 or v['steps']>longest[-1][0]:
                longest=sorted([*longest,(v['steps'],i,j,a,v['status'],v['refuels'],v['repairs'])],reverse=True)[:10]
        require(facts['cycle_commands']<=current['steps']-common and facts['cycles']<=len(traces)-current['success'],'cycle count')
        totals.update(current);extras.update(facts);extras.update(common=common)
        part[r['task_id']]=dict(hash=label,summary=current,cycles=facts['cycles'],reused=common)
        if i%240==0:print(mode,k,i,totals['steps'],flush=True)
    require(len(part)==(len(closure)if closed else 960),'coverage')
    if not closed:
        counts=read(root/'verified.json')['detail']['counts']
        require(all(counts[a]==totals[b] for a,b in (('alternatives','rides'),('commands','steps'),('wins','success')))and
                counts['shared_prefix']==extras['common'] and counts['positive_original']==original['success'] and
                counts['cycle_commands']==extras['cycle_commands'] and counts['cycles']==extras['cycles'],'totals')
    out=dict(registration=reg,traces=totals,base=original,collection=extras,checks=len(part),longest=longest,
             cases=save(dest/'maps.json',part),scope='All physics from commands. Cycle frequency from collection metadata. No fresh actor decisions.')
    print(name(dest),save(dest/'verified.json',out),totals['rides'],totals['steps'],extras['cycle_commands'],flush=True)
if __name__=='__main__':
    rows.cpu_only()
    for arg in sys.argv[2:]:measure(arg,sys.argv[1])
