"""M-53. Independent replay of recorded *training indices*, never of policies.
Both local tapes and the original draw stream must agree with the material actually used.
"""
from scope112 import *
import cutlist112
import ast,collections,zlib,bisect
import numpy as np
ENTRY=Path(__file__);BASE=X/'checks/offline-selection'/digest(ENTRY)[:10]
SIGNED={
    "scope112.py": "d3391329a1dc6ae68f3db418892985e83c0a7d586c1b701c2c43f59808ea4dcc",
    "cutlist112.py": "a16ec78a9a6b731531bd0e66a02d613fe20698ca76b20bcc5223c9523eae8b04",
    "offline112.py": "d5c0e276bc97e785a6cbac67dff574b94ef9cedc240c39cb402fb0426b86404f",
    "latefit112.py": "3065b31726ed1d1aaddaa537c682a3514a67d4bef25c90797c8d6b6b62bd968b",
    "checks/late-totals/2414dfb569/fixed.json": "76663160f1203a0714517d882d0cc186e963684a324481c00dd957511bace8ea",
    "checks/late-totals/2414dfb569/own.json": "5999c1312e9906df047b145f954ebaa76ef87eaa9db0dd4f02ef8ea16ccac371",
    "checks/bends/b7a1164f06/verified.json": "2788e58259e00a34baa86a91eea4fdcbbd62b8079926874061972001b03536e4",
    "corners/A/done.json": "1775f424ea777b69c88920300bfe8934ae03b4639b2142e516f7f296ae8813a5",
    "checks/margin/8dcf0d0afd/verified.json": "f55efd9a1cae7a7c122d1c62dfd8565b1d61e8812fbf1610711689cb0a61e46a",
    "new-margin/A/done.json": "33fd1a95e52063f210d86e5e763cd7f9b76dcd59ea186d3fa988216a3c0ba0a2"
}
RULES={
    "service_window_training": [
        "draw",
        "213a6b6dc12a8838e2271f9205268c00d401ad29e51b31898aeea8fd88d6f158",
        "3bbd19720cca548f185efb34ccd78251ac216165a00267b4d64e91f24034fd52"
    ],
    "service_leaf_training": [
        "loss",
        "793ce7a7a27975163b122b270c7d0db8bf5bd89b6250b081584017d48d513515",
        "793ce7a7a27975163b122b270c7d0db8bf5bd89b6250b081584017d48d513515"
    ],
    "service_window_returns": [
        "target",
        "e7c6a6c061a2a7448c5190c6aed9d6f2b1d8f28f5aabbaad1aefdae5f2598a39",
        "8efaa56fe95981af70830af0a17f087db650fadf36aafb093cc85cf435f109ab"
    ]
}
PATHS={'W44':('checks/bends/b7a1164f06/hist','corners/A'),'W45':('checks/margin/8dcf0d0afd','new-margin/A')}
def checked(path,expected):
    require(permitted(path)and not cutlist112.forbidden(path)and path.resolve()==path,'unsafe source')
    data=path.read_bytes()
    require(sha(data)==expected,'wrong digest '+name(path))
    return data
def preflight():
    hashes={}
    for rel,h in SIGNED.items():checked(X/rel,h)
    for k,(symbol,h1,h2)in RULES.items():
        parts=[]
        for d,h in ((e(110)/'archive-v1/registered',h1),(F,h2)):
            text=checked(d/(k+'.py'),h)
            obj,=[a for a in ast.parse(text).body if isinstance(a,ast.FunctionDef)and a.name==symbol]
            parts.append(sha(ast.dump(obj).encode()))
        require(parts[0]==parts[1],'changed function')
        hashes[symbol]=parts[0]
    return hashes
def material(k,s):
    p=X/PATHS[k][int(s=='own')]
    src=(p/'done.json'if s=='own'else (p.parent if k=='W44'else p)/'verified.json')
    report=json.loads(checked(src,SIGNED[src.relative_to(X).as_posix()]))
    key=report['encoded'if s=='own'else'data']
    return json.loads(zlib.decompress(checked(p/'data.z',key))),p,key
def tape(k,s):
    file='checks/late-totals/2414dfb569/'+s+'.json'
    stage=json.loads(checked(X/file,SIGNED[file]))['stages'][k]
    points=stage['points']
    draws=[];details=[];seed=None;inputs=None
    for point,budget in zip(points,(32,128),strict=True):
        addr=D/point['locus'];rec=point['receipt']
        expected=X/(f'late/{k}/A' if s=='own'else f'checks/stage-data/2d554e00ad/{k}/hist')
        require(addr==expected/f'{k}-{budget}/contract.json','unexpected contract name')
        contract=json.loads(checked(addr,point['sha']))
        if seed is None:seed=contract['seed'];inputs=contract['inputs']
        require(contract['stage']==k and seed==contract['seed']==95002 and contract['inputs']==inputs and
            contract['budget']==budget and contract['start_step']==len(draws),'wrong selection')
        if details:require(contract['parent']==details[-1]['key'],'wrong parent')
        candidates=[]
        for receipt in addr.parent.glob('gen-*/receipt.json'):
            home=receipt.parent
            require(home.resolve()==home,'generation alias')
            if not (home/'COMMIT').is_file():continue
            data=receipt.read_bytes()
            if (home/'COMMIT').read_bytes()!=sha(data).encode():continue
            meta=json.loads(data)
            if meta['identity']!=contract or meta['semantic']!=rec['key']:continue
            require(sha(pack({a:b for a,b in meta.items()if a not in ('state','semantic')}))==meta['semantic'] and
                    all(meta[a]==rec[a]for a in ('extra','parts','tape','weights')),'generation identity')
            candidates.append((home,sha(data)))
        require(len(candidates)==1,'ambiguous or missing signed receipts')
        home,receipt=candidates[0]
        extra=json.loads(checked(home/'extra.json',rec['extra']))
        raw=zlib.decompress(checked(home/'tape.bin',rec['tape']))
        local=[json.loads(line)for line in raw.splitlines()]
        require([z['step']for z in local]==list(range(len(draws)+1,budget+1)),'steps')
        ids=[z['indices']for z in local]
        require(all(len(row)==96 and all(type(x)is int and x>=0 for x in row)for row in ids),'ids')
        require(extra['draw_hash']==sha(np.asarray(ids,dtype='<i8').tobytes())and extra['draws']==budget*96,'draws')
        details.append(dict(contract=point['sha'],generation=name(home),receipt=receipt,key=rec['key'],tape=rec['tape'],
            rows=len(ids),items=len(ids)*96,draws=extra['draw_hash']))
        draws.extend(ids)
    require(len(draws)==128 and stage['cost']['draws']==12288,'volume')
    return inputs,draws,details
def bends(data,p,inputs,stream):
    ids=data['ids'];routes=data['diagonal']
    require(inputs['material']==sha(pack(data)) and len(ids)==len(set(ids))==inputs['ids'],'bends')
    table=collections.defaultdict(list);pools={};offsets=[0]
    for j,(tid,fam)in enumerate(zip(ids,data['families'],strict=True)):
        run=routes[tid];length=run['steps']
        require(fam==run['family']and length==len(run['commands'])and length>0,'route')
        for _ in range(8):offsets.append(offsets[-1]+length)
        v=data['visible'][tid]
        use=sorted(int(k)for k,flag in v.items()if flag['choice']and not flag['center'])
        if not use:continue
        table[fam].append(j)
        pools[j]=(sorted(map(int,v)),use[:1])
    families=[table[f]for f in sorted(table)]
    require(len(families)==10 and len(pools)==inputs['choice'],'candidates')
    actions=[];rewards=[];row=pos=0;shards={}
    for block in data['blocks']['diagonal']:
        part=block['file']
        require(re.fullmatch(r'[0-9]+\.npz',part)and block['offset']==pos and block['ids']==ids[row:row+len(block['ids'])],'shard order')
        file=p/'diagonal'/part
        require(file.resolve()==file and digest(file)==block['sha'],'shard hash')
        shards[part]=block['sha']
        with np.load(file,allow_pickle=False)as datafile:
            act,rew=datafile['action'],datafile['reward']
            require(act.shape==rew.shape==(block['n'],) and np.all(act<8) and np.isfinite(rew).all(),'draw shape')
            actions.append(act);rewards.append(rew)
        row+=len(block['ids']);pos+=block['n']
        require(offsets[row*8]==pos,'orientation count')
    require(row==len(ids),'complete blocks')
    actions=np.concatenate(actions);rewards=np.concatenate(rewards)
    for j,tid in enumerate(ids):
        x=routes[tid]
        require(bytes(actions[offsets[8*j]:offsets[8*j+1]])==bytes(map(int,x['commands'])),'reference actions')
    rng=np.random.default_rng(95002)
    out={'visible':[],'first':[]}
    for actual in stream:
        chosen=rng.integers(len(families),size=96)
        route,step=rng.random(96),rng.random(96)
        view=rng.integers(8,size=96)
        for i,index in enumerate(actual):
            candidates=families[chosen[i]]
            parent=candidates[int(route[i]*len(candidates))]
            choices=pools[parent][int(i>=80)]
            time=choices[int(step[i]*len(choices))]
            orient=int(view[i])
            block=bisect.bisect_right(offsets,index)-1
            require(0<=time<routes[ids[parent]]['steps'] and block==8*parent+orient and index-offsets[block]==time,'wrong draw')
            tid=ids[parent];r=routes[tid]
            key=(tid,r['commands'][:time],orient)
            # Teacher probabilities are not stored in these shards. Log the action and coefficient separately.
            out['visible'if i<80 else'first'].append((index,key,(int(actions[index]),float(rewards[index]))))
    return out,dict(routes=len(ids),eligible=len(pools),positions=pos,shards=shards,
                    eligible_hash=sha(pack([ids[i]for i in pools])))
def margin(data,p,inputs,stream):
    events=data['events'];trips=data['trips'];first={};count=0
    require(len(events)==inputs['rows']and sha(pack(events))==inputs['data'],'event hash')
    for i,rec in enumerate(events):
        tid=rec['id'];t=rec['step'];prefix=rec['prefix'];commands=trips[tid]['commands']
        require(len(prefix)==t<len(commands) and commands[:t]==prefix and int(commands[t])==rec['action'],'trip position')
        require(len(rec['values'])==8 and np.isfinite(rec['values']).all(),'values')
        if 'first' in rec['labels']:first[tid]=i;count+=1
    choices=[first[t]for t in sorted(first)]
    require(len(choices)==inputs['first'],'first events')
    rng=np.random.default_rng(95002)
    out=[];counts=collections.Counter()
    for actual in stream:
        require(actual==rng.choice(np.asarray(choices,dtype=np.int64),96).tolist(),'wrong margin draws')
        for index in actual:
            rec=events[index];tid=rec['id']
            require(index==first[tid],'wrong event')
            counts[tid]+=1
            out.append((index,(tid,rec['prefix'],0),(rec['action'],tuple(rec['values']))))
    n=inputs['mismatch_first'];freq=sorted(counts[tid]for tid in first)
    require(0<=n<=len(freq),'teacher discrepancies')
    return dict(first=out),dict(episodes=len(trips),events=len(events),eligible=len(first),
        eligible_hash=sha(pack(choices)),duplicate_first=count-len(first),unseen=freq.count(0),
        mismatch_first_exposure_bounds=[sum(freq[:n]),sum(freq[len(freq)-n:])])
def selected(rows):
    x=collections.Counter(pos for _,pos,_ in rows)
    t=collections.Counter(pos[0]for pos in x)
    return dict(n=len(rows),routes=len(t),positions=len(x),unrotated=len({k[:2]for k in x}),
          repeats=len(rows)-len(x),max_repeat=max(x.values()),unique_indices=len({i for i,_,_ in rows}),
          views=[sum(n for k,n in x.items()if k[2]==i)for i in range(8)],
          stream=sha(pack(rows)),keys=sha(pack([pos for _,pos,_ in rows])))
def bykey(rows):
    out={}
    for i,pos,y in rows:require(out.setdefault(pos,y)==y,'ambiguous position')
    return out
def compare(k,label,left,right):
    a=bykey(left);b=bykey(right);common=set(a)&set(b)
    x=collections.Counter(pos for _,pos,_ in left)
    y=collections.Counter(pos for _,pos,_ in right)
    same=collections.Counter()
    for (i,p,_),(j,q,_)in zip(left,right,strict=True):
        same['index']+=int(i==j);same['task']+=int(p[0]==q[0])
        same['position']+=int(p==q);same['index_only']+=int(i==j and p!=q)
    shared=dict(positions=len(common),tasks=len({p[0]for p in x}&{q[0]for q in y}),
         exposures=sum((x&y).values()),left_only=len(a)-len(common),right_only=len(b)-len(common))
    if k=='W44':
        shared['coefficient_changed']=sum(a[p][1]!=b[p][1]for p in common)
        shared['route_action_changed']=sum(a[p][0]!=b[p][0]for p in common)
        if label=='first':shared['one_hot_changed']=shared['route_action_changed']
    else:
        def maxima(v):return [i for i,w in enumerate(v)if w==max(v)]
        shared.update(recorded_action_changed=sum(a[p][0]!=b[p][0]for p in common),
                   returns_changed=sum(a[p][1]!=b[p][1]for p in common),
                   best_return_set_changed=sum(maxima(a[p][1])!=maxima(b[p][1])for p in common))
    return dict(same_slot=dict(same),shared=shared)
def inspect(k,s):
    data,p,key=material(k,s);inputs,rows,parts=tape(k,s)
    out,report=(bends if k=='W44'else margin)(data,p,inputs,rows)
    require(sum(len(r)for r in out.values())==128*96,'selection incomplete')
    return dict(code=inputs,material=key,parts=parts,bank=report,indices=sha(np.asarray(rows,dtype='<i8').tobytes()),
                by_type={a:selected(t)for a,t in out.items()}),out
def run():
    require(not BASE.exists(),'already issued')
    checks=preflight();result={}
    for k in ('W44','W45'):
        (fixed,a),(own,b)=[inspect(k,key)for key in ('fixed','own')]
        require(fixed['code']['actor']==own['code']['actor'],'teacher not fixed')
        diff={kind:compare(k,kind,a[kind],b[kind])for kind in a}
        result[k]=dict(fixed=fixed,own=own,comparison=diff,order=fixed['indices']==own['indices'])
    require(checks==preflight(),'drift')
    return dict(code=digest(ENTRY),registered=checks,actors=result,
       unit='Task ID, entire prefix before the decision, orientation. Shared counts use unique positions unless marked exposures.',
       limit='Different total banks. W44 first is a one-hot target; visible has only teacher identity here. W45 targets depend on logits and the eight returns. No gradient assertion.')
if __name__=='__main__':
    data=run()
    print(name(BASE),save(BASE/'verified.json',data))
