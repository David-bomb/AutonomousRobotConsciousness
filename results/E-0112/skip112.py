"""H-03. Is a discarded teacher draw free to remove? Counterfactual addresses only.
Run independently of the actual training on the same fresh S38 tables. Train nothing here.
"""
from scope112 import *
import studentproof112 as stu
from collections import Counter,defaultdict
import numpy as np
HERE=Path(__file__);BASE=X/'checks/skipped-addresses'/digest(HERE)[:10]
def generator(arm,decode,order,parents,seed,counts):
    state,native,data=stu.dp.streams(stu.st.LEARN/'S38',arm,'W1',dict(inputs=[decode['inputs'][0]],seed=seed))
    roles={k:defaultdict(lambda:defaultdict(list)) for k in ('anchor','old','new')}
    for j,(t,k) in enumerate(decode['mapping']):roles[k][order[t]][t].append(j)
    families=[]
    for source in roles.values():
        families.append([[tasks[t]for t in sorted(tasks)]for _,tasks in sorted(source.items())])
    support=[]
    for ok in (True,False):
        tasks=defaultdict(list)
        for j,r in enumerate(parents):
            if r['helpful']==ok:tasks[r['family']].append(j)
        support.append([tasks[k]for k in sorted(tasks)])
    g=state['pcg'];head=decode['width'];base=decode['offset']
    require(head==data['native_n']and base==head+len(decode['mapping']),'layout')
    def next_batch():
        taken=list(native()[:48])
        for options,n in zip(families,counts,strict=True):
            for family in g.integers(len(options),size=n):
                maps=options[family]
                rows=maps[g.integers(len(maps))]
                address=head+rows[g.integers(len(rows))]
                if len(taken)<72:taken.append(address)
        require(len(taken)==72,'frozen prefix')
        jumped=np.random.Generator(g.bit_generator.jumped())
        for groups,n in zip(support,[16,8],strict=True):
            for j in jumped.integers(len(groups),size=n):
                valid=groups[j];pick=valid[jumped.integers(len(valid))]
                taken.append(base+pick*8+jumped.integers(8))
        return taken
    return next_batch,g
def report(actual,v,parents,base):
    different=actual!=v
    n,m=different.shape
    require(m==96 and not np.any(different[0,:72]),'setup drift')
    counts={};first=None
    for part,a,b in (('native',0,48),('anchor',48,72),('side',72,96)):
        views=different[:,a:b];where=np.nonzero(views)
        counts[part]=dict(total=int(views.size),different=int(views.sum()),batches=int(views.any(axis=1).sum()),
            first=[int(where[0][0])+1,int(where[1][0])+a+1]if len(where[0])else None)
        if part=='side':
            maps=[r['task']for r in parents]
            def codes(z):
                p=(z[:,72:]-base)//8
                require(np.min(p)>=0 and np.max(p)<len(maps),'outside parents')
                return p
            x,y=codes(actual),codes(v)
            dist=np.bincount(y.ravel(),minlength=len(maps))-np.bincount(x.ravel(),minlength=len(maps))
            counts[part].update(task_changes=int((x!=y).sum()),first_batch_changes=int((x[0]!=y[0]).sum()),
                total_variation_rows=int(np.abs(dist).sum()//2),differences=dict(zip(maps,dist.tolist())))
    return counts
def run():
    label='S38';root=stu.st.LEARN/label
    verified=stu.qu.verified(root);spec=read(root/'registration.json')['spec']
    proof=read(stu.OUT/'S38.json')
    require(proof['registration']==verified['registration'] and proof['check']==digest(Path(stu.__file__)) and
        proof['updates']==2048 and spec['seed']==95002,'unconfirmed training')
    bank=stu.pair(root,'bank.json',proof['bank'])
    meta=stu.pair(X/'teachers/second','result.json',spec['teacher'])
    names={k:r['family']for k,r in meta['labels']['new'].items()}
    homes=[r for r in (X/'side',X/'native-direct')if(r/'verified.json').is_file()and read(r/'verified.json')['result']==spec['side']]
    require(len(homes)==1,'wrong bank')
    parents=stu.pair(homes[0],'result.json',spec['side'])['parents']
    indices=[];cursors={}
    for n in spec['sites']:
        key='S38-'+str(n)
        m,s,buf,info=stu.dp.fetch(root,'A',key,'updates',n)
        require(m['semantic']==proof['history'][key]['semantic'] and sha(buf)==sha(stu.dp.fetch(root,'B',key,'updates',n)[2]),'unsigned position')
        indices.extend(json.loads(row)['indices'] for row in buf.splitlines())
        require(len(indices)==n,'budget');cursors[n]=s['queue']['pcg']
    real=np.asarray(indices,dtype='<i8');out={}
    for arm,variant,size in [('A','original',[24,12,12]),('A','last-minus-one',[24,12,11]),('B','without-both',[24,0,0])]:
        feed,r=generator(arm,bank,names,parents,95002,size)
        issued=[];checks={}
        for i in range(1,len(indices)+1):
            issued.append(feed())
            if i in cursors:checks[i]=r.bit_generator.state==cursors[i]
        table=np.asarray(issued,dtype='<i8')
        measured=report(real,table,parents,bank['offset'])
        require(all(checks.values())==np.array_equal(real,table)==(variant=='original'),'test')
        require(not np.any(table[:,48:72]<bank['width']) and np.all(table[:,48:72]<bank['offset']),'anchor slots')
        out[variant]=dict(dropped=48-sum(size),tape=sha(table.tobytes()),cursor=checks,deltas=measured)
        print(name(BASE),variant,checks,{k:v['different'] for k,v in measured.items()})
    save(BASE/'verified.json',dict(validator=digest(HERE),proof=digest(stu.OUT/'S38.json'),results=out,
        meaning='Observed real issue compared with two simulated omissions, update and slot numbered from one. No parameter or performance effect inferred.'))
if __name__=='__main__':stu.st.torch.set_num_threads(1);run()
