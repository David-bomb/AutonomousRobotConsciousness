"""M-33 qualified endpoints. A/B receipts, forecasts, full parent transfer, and paired dev E-0018."""
from scope112 import *
import cutlist112
import llprop112 as f,llforecast112 as pred
import numpy as np
tx=f.tx
ENTRY=Path(__file__);BASE=X/'checks/llds-transfer-impact'/digest(ENTRY)[:10]
FORE=pred.BASE/'verified.json'
def forecast(label):
    require(digest(FORE)=='0ff0114ffb2392328e25425e13caa72b4f26c18f8f93e0bfb82da2bd86131c73' and
        read(FORE)['registration']==digest(pred.BASE/'registration.json'),'forecast')
    for p,h in read(pred.BASE/'registration.json')['inputs'].items():require(digest(D/p)==h,'forecast source '+p)
    return read(FORE)['report'][label]
def outcome(path,tag,weights):
    p=path/'A'/tag;report=read(p/'score.json');rides=read(p/'dev.json')
    for arm in 'AB':
        d=path/arm/tag
        require(report==read(d/'score.json')==read(path/'sync'/arm/(tag+'-dev.json')) and
           report['tape']==digest(d/'dev.json') and report['weights']==weights,'score')
    require(len(rides)==100 and report['wins']==sum(x['success']for x in rides) and
       report['steps']==sum(len(x['commands'])for x in rides),'dev totals')
    return rides,report
def setup(key,base):
    home=base/key
    reg=digest(home/'registration.json')
    spec=read(home/'registration.json')['spec']
    require(not (home/'STOP').exists()and reg==read(home/'verified.json')['registration'],'verified')
    for arm in 'AB':require(read(home/arm/'done.json')==read(home/'verified.json'),'pair')
    return home,spec
def offline(base,label,mode):
    root,config=setup(label,base)
    check=forecast(label);correct='old'if mode=='old'else 'new'
    path=f.data.verified()
    require(config['banks']['native']==path['reference'if mode=='old'else'native'],'native inputs')
    if label=='A11':
        require(config['banks']['goal']==path['goal'],'goal identity')
        w=(X/'cross' if mode=='old'else f.BASE/'offline')/'W1'
        inp=tx.fetch(w,'A','W1-8192','updates',8192)
        require(config['parent']==inp[0]['semantic'] and config['state']==inp[0]['parts'],'full transfer')
        prev=tx.fingerprint(inp[1])
    else:
        require(config['parent']==f.on.pair_input(tx.w_parent('W1'))['key'],'identical D25')
        prev=None
    parent=config['parent'];out={};tapes=[];nums=[]
    for (m,s,r,idx),boundary in zip(f.offline_tape(root,'A',label),check['sites'],strict=True):
        ident=m['identity'];b=ident['budget'];tag=ident['branch'];want=boundary[correct]
        require(ident['parent']==parent and b==boundary['budget'] and sha(pack(s['queue']['pcg']))==want['pcg'],'boundary')
        if prev is not None:require(prev==ident['initial'],'did not carry full state')
        if mode!='fixed':require(pred.matrix(idx)==want['issued'],'issued indices')
        tx.verify_off(s)
        sec=tx.fetch(root,'B',tag,'updates',b)
        require(tx.receipt(m)==tx.receipt(sec[0]) and tx.fingerprint(s)==tx.fingerprint(sec[1]),'state A/B')
        parent=m['semantic'];prev=tx.fingerprint(s)
        dev,score=outcome(root,tag,m['weights'])
        out[str(b)]=dict(end=m['end'],initial=ident['initial'],parent=ident['parent'],proof=tx.receipt(m),dev=dev,score=score,
            loss_sum=sum(g['loss'] for g in r),norm_sum=sum(g['norm']for g in r),updated=len(r),draws=pred.matrix(idx))
        tapes.extend(r);nums.append(idx)
    if mode=='fixed':
        require(pred.matrix(np.concatenate(nums))==check['fixed_hash'],'expected fixed issuance')
    return out,tapes
def firstchange(x,y,fields):
    return {k:next((i.get('step',i.get('group')) for i,j in zip(x,y)if i[k]!=j[k]),None)for k in fields}
def pairs(a,b):
    require(list(a)==list(b),'budgets')
    result={}
    for k in a:
        left=a[k];right=b[k]
        d=tx.compare(left['dev'],right['dev'])
        require(left['score']['wins']==d['common']+len(d['lost'])and right['score']['wins']==d['common']+len(d['gained']),'joined maps')
        state_equal={name:left['proof']['parts'][name]==right['proof']['parts'][name]for name in left['proof']['parts']}
        result[k]=dict(comparison=d,parts_equal=state_equal)
        print(k,left['score']['wins'],right['score']['wins'],'detour',d['left'].get('detour',0),d['right'].get('detour',0),
             'common',d['common'],'gained',len(d['gained']),'lost',len(d['lost']),'same paths',d['identical'],flush=True)
    return result
def without_dev(out):return {k:{f:v for f,v in row.items()if f!='dev'}for k,row in out.items()}
def clinical(label,include_fixed):
    allruns={'old':X/'cross','new':f.BASE/'offline'}
    if include_fixed:allruns.update(fixed=f.BASE/'fixed')
    parts={k:offline(home,label,k)for k,home in allruns.items()}
    comparisons=[('old','new')]
    if include_fixed:comparisons.extend([('old','fixed'),('fixed','new')])
    values={}
    for x,y in comparisons:
        before,t=parts[x];after,u=parts[y]
        first=firstchange(t,u,['indices','loss','norm'])
        require(len(t)==len(u),'exposure count')
        if label=='W1'or x=='fixed':
            first_key=next(iter(before));require(before[first_key]['initial']==after[first_key]['initial'],'same initialization')
        print(label,x,y,first,flush=True)
        values[x+'-'+y]=dict(first=first,sites=pairs(before,after))
    return dict(results={k:without_dev(d[0])for k,d in parts.items()},effects=values)
def online(home,label,mode):
    root,config=setup(label,home)
    parent=(X/'cross'if mode=='old'else f.BASE/'offline')/label
    n=8192 if label=='W1'else 24576
    p=tx.fetch(parent,'A',f.tx.tagfit(label,n),'updates',n)[0];out={};blocks=[];tape=b'';prev=None
    require(config['ancestor']==tx.receipt(p),'corresponding initialization')
    for c in config['budgets']:
        if c['budget']>65536:continue
        n=c['budget'];title=f.on.tag(config['name'],n)
        m,s,t,detail=tx.fetch(root,'A',title,'groups',n)
        a,b,v,_=tx.fetch(root,'B',title,'groups',n)
        require(t.startswith(tape)and t==v and tx.receipt(m)==tx.receipt(a)and tx.fingerprint(s)==tx.fingerprint(b),'online receipt')
        r=m['identity']
        require(r['parent']==p['semantic'] and r['config']['initial_tensors']==config['ancestor']['weights'] and
            r['prefix']==sha(tape) and (prev is None or prev==r['before']),'online chain')
        rows=[json.loads(line)for line in t.splitlines()]
        require(len(rows)==m['end']['groups'] and sum(len(g['rides'])for g in rows)==4*len(rows)and not rows[-1]['pending'] and
              rows[-1]['commands']==m['end']['commands']>=n and rows[-1]['updates']==m['end']['updates']==2*len(rows),'volume')
        blocks.append(dict(cut=n,proof=tx.receipt(m),end=m['end'],tasks=r['tasks'],options=r['options'],cfg=c))
        tape=t;p=m;prev=tx.fingerprint(s)
    require(n==65536,'consumed endpoint')
    dev,score=outcome(root,title,p['weights'])
    out[str(n)]=dict(blocks=blocks,proof=tx.receipt(p),parent=config['ancestor'],dev=dev,score=score,wins=sum(g['wins'] for g in rows))
    return out,rows
def grpo(label):
    x,t=online(X/'online',label,'old');y,u=online(f.BASE/'online',label,'new')
    for a,b in zip(x['65536']['blocks'],y['65536']['blocks'],strict=True):
        require(all(a[k]==b[k]for k in ('cut','tasks','options','cfg')),'matched GRPO')
    first=firstchange(t,u,['task','rides','adv','norms','mean_loss','commands'])
    print('GRPO',label,first,flush=True)
    return dict(results=dict(old=without_dev(x),new=without_dev(y)),first=first,effects=pairs(x,y))
def main(stage):
    tx.torch.set_num_threads(1)
    jobs={'W1':lambda:clinical('W1',False),'A11':lambda:clinical('A11',False),'fixed':lambda:clinical('A11',True),
           'R28':lambda:grpo('W1'),'R34':lambda:grpo('A11')}
    paths=[ENTRY,Path(cutlist112.__file__),f.ENTRY,f.data.ENTRY,f.PROOF,pred.ENTRY,FORE,f.data.MAN,
       X/'cross112.py',X/'transfer112.py',X/'offline112.py',F/'service-diagnosis-dev-20261215/required-dev.csv']
    r=save(BASE/'registration.json',dict(inputs={name(q):digest(q)for q in paths},sites=list(jobs),score='dev E-0018 only, no selection'))
    if stage=='before':
        for k in ('W1','A11'):
            p,t=offline(X/'cross',k,'old');g,v=online(X/'online',k,'old')
            save(BASE/(k+'-before.json'),dict(offline=without_dev(p),online=without_dev(g)))
            print(name(BASE),k,len(t),len(v))
        return
    if stage=='end':
        f.ar.main('check')
        proofs={k:digest(BASE/(k+'.json'))for k in jobs}
        require(read(BASE/'A11.json')['effects']['old-new']==read(BASE/'fixed.json')['effects']['old-new'],'recheck natural')
        print(name(BASE),save(BASE/'verified.json',dict(registration=r,proofs=proofs)))
        return
    require(stage in jobs,'stage')
    out=jobs[stage]()
    if stage in ('W1','A11','fixed'):label='W1' if stage=='W1'else 'A11';kind='offline'
    else:label='W1'if stage=='R28'else'A11';kind='online'
    require(out['results']['old']==read(BASE/(label+'-before.json'))[kind],'baseline')
    print(name(BASE),stage,save(BASE/(stage+'.json'),out))
if __name__=='__main__':main(sys.argv[1])
