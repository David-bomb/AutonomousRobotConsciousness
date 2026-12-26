"""H-03/H-13. Trace each of the 84 writers to the actual supervised rows consumed by W28 and A26.
A matched draw can carry a zero gradient. We do not infer a counterfactual change from its presence.
"""
from scope112 import *
import drawproof112 as ledger
import numpy as np,collections,zlib
HERE=Path(__file__)
DIR=X/'checks/draw-attribution'/digest(HERE)[:10]
PPO=('grpo-g32-ppo-s95002','llds-g32-ppo-s95002')
def main(key):
    ledger.torch.set_num_threads(1)
    require(key in ('W0','W1','A00','A01','A10','A11','A0P','A1P'),'label')
    source=ledger.sources(key);historical=key[1]=='0'
    rec=ledger.LOC/(key+'.json');verified=read(rec)
    require(verified['registration']==digest(source/'registration.json')and verified['check']==digest(X/'drawproof112.py'),'verified draws')
    bank=ledger.train.OLD if historical else ledger.train.PACKED
    signed=read(bank/'verified.json')
    require(signed['registration']==digest(bank/'registration.json'),'bank')
    proof=signed if historical else signed['detail']
    prefix=bank if historical else bank/'A'
    require(proof['data']==digest(prefix/'selected.z'),'selection')
    if not historical:require(proof['data']==digest(bank/'B/selected.z'),'selection B')
    series=json.loads(zlib.decompress((prefix/'selected.z').read_bytes()))
    branches=series['counts'];actual=series['native']
    require(len(branches)==84 and set(PPO)<=set(branches),'cohort')
    sig,_,edge,order=ledger.bank(prefix,'native')
    require(sig==proof['native']['file']==verified['inputs'][0] and
        [k for k,p,f in order]==sorted(actual),'reordered')
    custodians=[actual[k]['source_branch']for k,_,_ in order]
    require(collections.Counter(custodians)==series['branches'],'selection counts')
    expected=8192 if key.startswith('W')else 24576
    off=0 if expected==8192 else 8192
    frames=[];goals=0;timestamps=[]
    for tag,part in sorted(verified['batches'].items(),key=lambda x:x[1]['end']):
        require(part['begin']==off,'gap')
        both=[ledger.fetch(source,s,tag,'updates',part['end'])for s in ('A','B')]
        (ma,_,tape,_),(mb,_,peer,_)=both
        require(ma['semantic']==mb['semantic']==part['key'] and tape==peer and ma['identity']['inputs'][0]==sig,'A/B')
        changes=[json.loads(line)for line in tape.splitlines()]
        require([v['step']for v in changes]==list(range(off+1,part['end']+1)),'update range')
        idx=np.array([v['indices']for v in changes],dtype='<i8')
        require(idx.shape==(len(changes),96)and sha(idx.tobytes())==part['manifest'],'batch sequence')
        n=96 if expected==8192 else 48
        require(np.all((idx[:,:n]>=0)&(idx[:,:n]<edge[-1])) and np.all(idx[:,n:]>=edge[-1]),'channel assignment')
        goals+=idx[:,n:].size
        ix=np.searchsorted(edge,idx[:,:n],side='right')-1
        frames.append(ix)
        timestamps.append(dict(stage=tag,commands=0,steps=[off+1,part['end']],proof=part['key'],sha=part['manifest']))
        off=part['end']
    require(off==expected,'end')
    sequence=np.concatenate(frames);length=sequence.size
    draws=np.bincount(sequence.reshape(-1),minlength=len(order)*8).reshape((len(order),8))
    by=collections.defaultdict(list);items={}
    for i,(k,_,_)in enumerate(order):
        q=actual[k];actor=custodians[i]
        require(np.all(np.diff(edge[i*8:i*8+9])==len(q['commands']))and q['success'],'episode structure')
        by[actor].append(i)
        items[k]=dict(branch=actor,group=q['source_group'],member=q['source_ride'],route=sha(q['commands'].encode('ascii')),
            draws=draws[i].tolist(),steps=q['steps'],id=i)
    counts={}
    for actor,record in sorted(branches.items()):
        members=by.get(actor,[])
        ix=np.flatnonzero(np.isin(sequence//8,members).any(axis=1)) if members else []
        counts[actor]=dict(seen=record['seen'],candidates=record['wins'],chosen=len(members),
          presented=int(draws[members].sum()),batches=int(len(ix)),first_step=int(ix[0])+1+(0 if expected==8192 else 8192)if len(ix)else None)
    require(sum(v['presented']for v in counts.values())==length and length+goals in (786432,1572864),'charges')
    output=dict(implementation=digest(HERE),draws=digest(rec),bank=digest(bank/'verified.json'),key=key,
        kind='native draws only, steps local to each continuation, no gradient implication',cuts=timestamps,actors=counts,selected=items,
        nominal=expected,indices=sha(sequence.astype('<i8').tobytes()),native=length,goal=goals,
        unused=sum(v['presented']==0 for v in counts.values()),hit=len(order),unseen_rows=int((draws==0).sum()))
    result=DIR/(key+'.json')
    save(result,output)
    print(name(result),len(order),length,goals,'writers',84-output['unused'],'ppo',[counts[a]for a in PPO],flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:main(key)
