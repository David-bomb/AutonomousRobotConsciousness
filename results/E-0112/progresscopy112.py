"""Uncompressed complementary snapshot of published controls through the third ordered substitution.
The archive is local. This utility does not import an optimizer, policy or environment.
"""
from scope112 import *
import cutlist112
import freshcopy112 as disk
HERE=Path(__file__);C=X/'checks'
BASE=C/'progress-copies'/digest(HERE)[:10];DATA=BASE/'files'
ORD=C/'successive-inputs/e299d1b4a7'
GROUP=C/'controlled-groups/27c1509199'
FUN=C/'dispersion-order/a4c641950d';EVAL=C/'dispersion-order-dev/f393a29b0f'
PAIR=C/'live-return-source/148ff03835';LABEL=C/'issued-intents/a72693047e'
COST=C/'late-totals/2414dfb569'
STAGES=C/'service-by-source/da73f2cb50'
TARGETS=[C/'terminal-controls/83cb6da5d3',GROUP/'joint',GROUP/'return',PAIR/'alternative',FUN,EVAL]
def collect(i):
    require(i in (2,3),'limit')
    inputs={};commits={};endpoints={};counts={}
    cohorts=TARGETS+[ORD/('input-'+str(k))for k in range(1,i+1)]
    for root in cohorts:
        disk.safe(root)
        file=root/('frozen.json' if root==FUN else 'verified.json')
        disk.add(file,inputs)
        for f in root.iterdir():
            if f.name=='files':continue
            if f.is_dir():disk.files(f,inputs)
            else:disk.add(f,inputs)
        if root.parent==ORD:
            issue=read(root/'registration.json')['spec']['plan']
            require(issue==read(ORD/'registration.json')['spec']['plan'][issue['case']],'plan')
            summary=read(file)
            require(summary['registration']==digest(root/'registration.json')and
                set(summary['rows'])==set(issue['remaining']) and all(digest(root/k/'verified.json')==h for k,h in summary['rows'].items()),'incomplete comparison')
            last=root/'M1';sc=read(last/'score.json');weights=read(last/'verified.json')['receipt']['receipt']
            dev=read(last/'dev.json')
            require(len({x['name']for x in dev})==len(dev)==100 and all(x['name'].startswith('e18-dev-')for x in dev) and
                sum(t['success']for t in dev)==sc['wins'] and digest(last/'dev.json')==sc['tape'] and sc['weights']==weights['weights'],'endpoint')
            endpoints[root.name]=dict(ledger=weights['key'],actor=weights['weights'],dev=sc['tape'],wins=sc['wins'],boundaries=len(summary['rows']))
    for f in (HERE,disk.ENTRY,X/'scope112.py',Path(cutlist112.__file__),ORD/'registration.json',ORD/'before.json',PAIR/'verified.json',
        X/'late/M1/durable.json',disk.BASE/'M1.json',C/'frontier-input/36ef686028/verified.json',A/'seal.json',X/'archive-supplement/seal.json',
        C/'code-after-m1/ecc08a592e/baseline.json',X/'portable-v1/seal.json'):
        disk.add(f,inputs)
    for k in ('tail','joint','pair','return',*map(str,range(1,i+1))):
        proof=LABEL/(k+'.json');disk.add(proof,inputs);t=read(proof)
        require(t['count']==len(t['claims']) and t['count']>0,'ownership')
        for f,v in t['claims'].items():
            require(D/f in inputs and inputs[D/f]['sha256']==v['marker'],'proof scope')
            disk.add(D/f,inputs,v['marker'])
        for f,h in t['sources'].items():disk.add(D/f,inputs,h)
        counts[k]=t['count']
    for k in ['0','9',*map(str,range(1,i+1))]:
        disk.add(COST/(k+'.json'),inputs)
        disk.add(STAGES/(k+'.json'),inputs)
    for k in ('return','matched-return'):disk.add(COST/(k+'.json'),inputs)
    for token in 'exclusive claim claimtrack progressive workmatched matchedlate pathstages interventions latetotals seedactions seedgroups detourtime postclosure'.split():
        disk.add(X/(token+'112.py'),inputs)
    for f in sorted(inputs):
        if f.name!='state.pt':continue
        parent=f.parent;receipt=parent/'receipt.json';doc=read(receipt)
        require((parent/'COMMIT').read_text('ascii')==digest(receipt) and
            read(parent.parent/'contract.json')==doc['identity'],'receipt '+name(parent))
        for k,r in [('state','state.pt'),('tape','tape.bin'),('extra','extra.json')]:
            require(inputs[parent/r]['sha256']==doc[k],'payload '+name(parent))
        commits[name(parent)]=dict(key=doc['semantic'],parent=doc['identity']['parent'],weights=doc['weights'],
           receipt=digest(receipt),parts=doc['parts'],budget=doc['end'])
    require(all(sum(c['key']==r['ledger']for c in commits.values())==1 for r in endpoints.values()),'unique endpoint')
    unique={v['sha256']:v['bytes']for v in inputs.values()}
    return dict(level=i,entries=len(inputs),objects=len(unique),bytes=sum(unique.values()),states=len(commits),
      files={name(k):v for k,v in sorted(inputs.items())},actors=commits,endpoints=endpoints,claims=counts,
      prior=digest(disk.BASE/'M1.json'),policy='Exact file bytes at distinct paths. Earlier material is retained under the original manifests.')
def run(mode):
    require(mode in ('prior','current','verify'),'mode')
    i=2 if mode=='prior'else 3
    data=collect(i)
    if i==3:
        before=read(BASE/'2.json')
        require(all(data['files'][k]==v for k,v in before['files'].items()),'input drift')
    ledger=BASE/(str(i)+'.json')
    for f,r in data['files'].items():
        target=DATA/r['sha256'];src=D/f
        if mode!='verify' and not target.exists():save(target,src.read_bytes())
        disk.safe(target)
        require(not os.path.samefile(src,target)and target.stat().st_size==r['bytes']and digest(target)==r['sha256'],'archive '+f)
    if mode=='verify':require(read(ledger)==data,'changed input')
    else:save(ledger,data)
    result={k:v for k,v in data.items() if k not in ('files','actors','policy')}
    result.update(manifest=digest(ledger),procedure=digest(HERE))
    if mode=='verify':print('recheck',save(BASE/'verified.json',result),flush=True)
    print(name(BASE),mode,result,flush=True)
if __name__=='__main__':run(sys.argv[1])
