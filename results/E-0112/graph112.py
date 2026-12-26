from scope112 import *
import collections
def graph():
    inv=read(X/'inventory.json')
    chain=read(e(105)/'audit-20261217/chain.json')
    nodes=chain['nodes']
    edges=read(F/'review-20261216/lineage.json')['training_dependencies']
    role={'M1','U46','S37','H33','X32','R28'}
    for t in tuple(role):
        while t:
            role.add(t);t=nodes[t]['parent']
    branches=read(e(109)/'support-v1/manifest.json')['cut']
    first=read(F/'native-exposure/through-registered.json')['branches']
    lookup=collections.defaultdict(list)
    for t,d in nodes.items():
        p=D/d['path'];require(digest(p)==d['weight'],t)
        d['reference']=t not in role
        d['parent_sha256']=nodes[d['parent']]['weight'] if d['parent'] else None
        d['state_mode']='same learner' if t.startswith('B') and t[1:].isdigit() and int(t[1:])<=12 and t!='B00' else 'weights + Adam and sampler' if t=='A26' else 'fresh' if t=='B00' else 'weights or transformation'
        d['state_candidates']=[name(x) for path in (p.parent,p.parent.parent) for x in (path/'state.pt',path/'state.pt.gz',path/'optimizer.pt') if name(x) in inv]
        d['seed']=d.get('seed',95007 if t=='R45' else 95002)
        lookup[d['weight']].append(t)
    pred=[]
    prefix=['E-0096/excess-v1/'+a for a in ('p1-n16','p2-n16','p2-n32','p2-n80')]+['E-0099/uniform-80']+[f'E-0100/block-{i:03d}' for i in range(1,7)]
    old=read(e(96)/'legacy-blocks.json')['blocks']
    h=None
    for d in prefix:
        p=R/d;cfg=p/('registered.json' if d in old else 'plan.json')
        c=read(cfg); meta=old.get(d,{}).get('inputs',{})
        v=dict(path=d,sha256=digest(p/'weights.pt'),state=digest(p/'state.pt.gz'),parent=h,config=digest(cfg),budget=c['budget'],seed=meta.get('deck_seed',c.get('seed')),sampler=meta,unit='commands + full coverage')
        pred.append(v);h=v['sha256']
    lookup[h].append('SARSA100')
    for root in ('grpo-mixed-low','grpo-mixed-normal','grpo-adaptive-distance'):
        prev=h if 'mixed' in root else read(e(101)/root/'config.json')['weights']
        for p in sorted((e(101)/root).glob('b[0-9][0-9][0-9]*')):
            c=read(p/'plan.json')
            v=dict(path=name(p),sha256=digest(p/'weights.pt'),state=digest(p/'state.pt.gz'),parent=prev,config=digest(p/'plan.json'),budget=c['budget'],seed=c['seed'],unit='commands + full coverage')
            pred.append(v);prev=v['sha256'];lookup[prev].append(name(p))
    for t,r in branches.items():
        p=F/'runs'/t/str(r['budget'])
        conf=read(p/'config.json')
        require(digest(p/'weights.pt')==r['weights'],t)
        r.update(config=conf,regfile=digest(p/'config.json'),path=name(p),state_available=name(p.parent/'state.pt') in inv,role='native-345',winner=chain['native_bank']['branches'].get(t))
        if t in first:r['W28']=first[t]
        lookup[r['weights']].append(t)
    for t,r in branches.items():
        v=r['config'].get('initial')
        r['parents']=lookup.get(v,[]) if isinstance(v,str) else []
    for p,h in read(e(105)/'registration.json')['archives'].items():
        require(digest(e(101)/p)==h,p)
    need={t:r['config'].get('initial') for t,r in branches.items() if not r['parents']}
    d=dict(study='E-0112',main=nodes,teacher=pred,extras=edges,candidates=branches,unknown=need,
           block_history=read(e(105)/'registration.json')['archives'],training_sources={'v1':'E-0096 → E-0099 → E-0100 → E-0101 normal / low → adaptive. Grants and progression chosen as in historical registration. Fresh E-0102.','inputs':['E-0096/train.jsonl','E-0099/train.json','E-0100/training-bank.json','E-0095/data/train.jsonl','E-0093/data/train.jsonl','E-0103/family-frontier/train.json','E-0018/data/dev.jsonl']},
           limits='Full states at earlier budgets not inferred from later state.pt. Source extensions and rejected candidates tracked separately. Seed on inherited transformations denotes environment default only.')
    print('sources',len(pred),'nodes',len(role),'branches',len(branches),'unknown',len(need),'unique',len(set(map(str,need.values()))))
    print('BATCH',sum(v['budget'] for v in first.values()),sum(v['budget'] for v in branches.values()))
    print('pinned',save(X/'dependencies.json',d))
if __name__=='__main__':graph()
