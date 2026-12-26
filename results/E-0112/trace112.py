"""Verify the low->adaptive course, reconstruct replay order, compare actual A/B states to strict E-0105."""
from bridge112 import *
import collections
U=X/'early'
V=e(105)
def destination():return X/'checks/course'/digest(Path(__file__))[:10]
def original():
    plans=read(V/'registration.json')['blocks'];s=low_pools();bank=teach();levels={};size=100
    out=[]
    for j,b in enumerate(plans,1):
        p=next((e(101)/b['phase']).glob(f'b{j if j<6 else j-5:03d}*'))
        if j<=5:seed,pools=s[j-1];d=[]
        else:
            seed=101970+j-5
            pools=adaptive(bank,levels,size,j-5)
            d,size=advance(pools,lines(p/'train.jsonl'),levels,size,j-5)
        require(fingerprint(pools)==b['signature'] and seed==b['seed'],'archives')
        out.append((seed,pools,d))
    return out
def actual_schedule():
    reg=digest(U/'registration.json')
    b,s=[read(U/arm/'B00.json') for arm in ('A','B')]
    require(b==s and all(read(U/'sync'/arm/'B00.json')==b for arm in ('A','B')),'B00')
    require(all(b['schedule']==digest(U/arm/'pools.json') for arm in ('A','B')),'schedule')
    chosen=read(U/'A/teacher.json')
    require(chosen==read(U/'B/teacher.json'),'winner')
    scores=chosen['scores']
    winner=min(('normal','low'),key=lambda a:(-scores[a]['wins'],scores[a]['bumps']/scores[a]['steps']))
    require(winner==chosen['chosen'],'winner')
    earlier=read(U/'sync/A'/(winner+'5.json'))['key']
    plans=low_pools();bank=teach();levels={};size=100;dec={}
    for i in range(1,8):
        t='adapt'+str(i)
        spec,match=contract_of(U,'A',t,'commands',8192)
        require(spec['parent']==earlier and spec['registration']==reg,'teacher parent')
        m,st,tape,info=load(U/'A'/t,spec)
        require(receipt(m)==match,'teacher')
        earlier=m['semantic']
        pools=adaptive(bank,levels,size,i)
        require(spec['data']==fingerprint(pools),'adaptive tasks')
        d,size=advance(pools,[json.loads(line) for line in tape.splitlines()],levels,size,i)
        require(all(read(U/arm/t/'decisions.json')==dict(decisions=d,size=size) for arm in ('A','B')),'adaptive decisions')
        dec[i+5]=d;plans.append((101970+i,pools))
    require(earlier==b['teacher'] and sha(pack(plans))==b['schedule'],'teacher trace')
    return plans,b,chosen,dec
def orders():
    actual,seed,leader,dec=actual_schedule()
    former=original()
    compare={}
    for i,((s,p),(r,q,d)) in enumerate(zip(actual,former,strict=True),1):
        require(s==r,'seeds')
        a={r['name']:r['after'] for r in d};b={r['name']:r['after'] for r in dec.get(i,[])}
        slots=[]
        for x,y in zip(p,q,strict=True):
            left=[r['name'] for r in x];right=[r['name'] for r in y]
            slots.append(dict(new=len(left),old=len(right),same=left==right,common=len(set(left)&set(right)),
                aligned=sum(u==v for u,v in zip(left,right)),identical=sha(pack(x))==sha(pack(y))))
        compare[i]=dict(seed=s,same=fingerprint(p)==fingerprint(q),actual=fingerprint(p),archive=fingerprint(q),pools=slots,
                  decisions=len(a.keys()&b.keys()),changed=sum(a[k]!=b[k] for k in a.keys()&b.keys()),
                  missing=len(a.keys()-b.keys()),added=len(b.keys()-a.keys()))
    require(all(compare[i]['same'] for i in range(1,7)),'common expected')
    archive=read(V/'A/scratch/b01/initial.json')['start']
    require(seed['weights']==archive['weights'],'fresh tensors')
    out=dict(leader=leader,teacher=seed['teacher'],input=seed,strict_initial=archive,plans=compare,
             first=next((i for i in compare if not compare[i]['same']),None))
    print('teacher',out['first'],[(i,x['changed'],x['added'],x['missing']) for i,x in compare.items()])
    save(destination()/'plans.json',out)
def counters(rows):
    returns=[r['actual_return'] for r in rows]
    require(len(rows)%4==0,'complete groups')
    return dict(episodes=len(rows),groups=len(rows)//4,commands=sum(r['steps'] for r in rows),wins=sum(r['success'] for r in rows),
        varied=sum(len(set(returns[i:i+4]))>1 for i in range(0,len(rows),4)),starts=collections.Counter(r['commands'][0] for r in rows),
        all_actions=collections.Counter(''.join(r['commands'] for r in rows)),reward=sum(returns),bumps=sum(r['bumps'] for r in rows))
def discrepancy(a,b):
    ca=cb=0
    for i,(r,s) in enumerate(zip(a,b)):
        moved=r['commands']!=s['commands']
        if r['name']!=s['name'] or moved or r!=s:
            x,y=r['commands'],s['commands']
            d=next((j for j,(aa,bb) in enumerate(zip(x,y)) if aa!=bb),min(len(x),len(y)))
            return dict(row=i+1,new=r['name'],old=s['name'],fields=sorted(k for k in r.keys()|s.keys() if r.get(k)!=s.get(k)),
                   command_new=ca+d+1,command_old=cb+d+1,new_action=x[d:d+1],old_action=y[d:d+1],common_commands=d)
        ca+=r['steps'];cb+=s['steps']
    if len(a)!=len(b):return dict(row=min(len(a),len(b))+1,tail=[len(a),len(b)])
def state_fields(st):
    return dict(commands=st['counters']['commands'],updates=st['counters']['updates'],last_loss=st['counters']['last_loss'],
        weights=initial_weights(st['net']),adam=fingerprint(st['adam']),shuffle=fingerprint(st['rng']['random']),
        cpu=fingerprint(st['rng']['cpu']),gpu=fingerprint(st['rng']['gpu']))
def difference_queue(q,rows,w):
    # Old tags b01/.. and E112 B01/.. identify blocks and do not enter random choice.
    v=copy.deepcopy(q);v['seen']={r['name'] for r in rows}
    retries=[[a,b,c.lower(),*z] for a,b,c,*z in v['retries']]
    v['retries']=[tuple(row) for row in retries]
    v['weak']={n:(r.lower(),*pack_) for n,(r,*pack_) in v['weak'].items()}
    return fingerprint(v)==w['draws'],retries
def position(n):
    control=read(destination()/'plans.json')
    out={};parent=sha(pack(control['input']))
    for i in range(1,n+1):
        t=f'B{i:02}';b=V/'A/scratch'/t.lower()
        v,r=contract_of(U,'A',t,'commands',8192)
        require(v['parent']==parent and v['data']==control['plans'][str(i)]['actual'],'own ancestry')
        m,st,tape,info=load(U/'A'/t,v)
        require(receipt(m)==r,'receipt')
        v2,q=contract_of(U,'B',t,'commands',8192)
        m2,st2,tape2,info2=load(U/'B'/t,v2)
        require(v==v2 and receipt(m2)==q==r and tape==tape2 and fingerprint(st)==fingerprint(st2) and info==info2,'two isolated arms')
        parent=m['semantic']
        rows=[json.loads(line) for line in tape.splitlines()]
        reference=read(b/'train-result.json')
        require(reference['tape_sha256']==digest(b/'train.jsonl'),'old trace')
        old=lines(b/'train.jsonl');last=lines(b/'waves.jsonl')[-1]
        state=state_fields(st);same={k:n0==last[k] for k,n0 in state.items()}
        aligned,retries=difference_queue(st['queue'],rows,last)
        a,before=counters(rows),counters(old)
        require(a['commands']==info['commands'] and a['varied']==info['nonconstant'] and before['commands']==reference['commands'],'actual rates')
        changes=discrepancy(rows,old)
        out[t]=dict(actual=a,reference=before,proof=r,paired=True,strict_state=same,retries=retries==read(b/'retry.json'),
              historical_queue=aligned,first=changes,updates=info['updates'],archive_updates=reference['updates'],starts=info['first_maps'])
        print(t,'new/old',a['commands'],before['commands'],'same',changes is None,'fields',[k for k,v0 in same.items() if not v0],
              'queue',aligned,'retries',out[t]['retries'],flush=True)
        save(destination()/(t+'.json'),out[t])
    return out
if __name__=='__main__':
    if sys.argv[1]=='plans':orders()
    elif sys.argv[1]=='old':
        x=original();print(len(x),[len(p[0]) for s,p,d in x])
    else:position(int(sys.argv[1]))
