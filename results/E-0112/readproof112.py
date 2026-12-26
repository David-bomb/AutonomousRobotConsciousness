"""M-22. Audit observed read names with Windows semantics. Operates only on confirmations.
No redirection of a training file and no expansion of a training allowlist.
"""
from scope112 import *
import lineage112 as lineage,access112 as paths
from unittest.mock import patch
import collections
HERE=Path(__file__)
WHERE=X/'checks/readproof'/digest(HERE)[:10]
ROOT=paths.ROOT
BASE=lineage.decode
BASE_CLASS=paths.classify
BASE_APPROVED=lineage.approved
BLOCKED={s.casefold()for s in lineage.BLOCKS}|{'portable-v1','portable','archive','late-plan'}
SAFE={
 'archive-v1/seal.json':'c0ca4156a3c6434ac24b4356f33587583272f8d5667b918c331e0c5f1750cb1f',
 'checks/training-ids.json':'789cb11eac67f4ef02fb69d11cd3128fceb63bf20914ce879750ca7ded4477dd',
 'late-plan/schedule.json':'78b621a21fcdfc19fcbf5e6d70c541c2a4703efedda7b78dac6c776ca6d35849',
 'late-plan/verified.json':'592622d1e07041db62d26aa4e04f441ecb457ffd6c6bde94a0013dcbd29779cb'}
PIN={'lineage112.py':'9cb4377584582c4b867b84f225477ce0ae8893b1b1b039ae4023158f00cc8bf2',
     'access112.py':'9b31624289fc3e6c04342f2c07b2af667a56bde8229b804eb8b3454d490438e2'}
def evidence():
    for k,h in (SAFE|PIN).items():require(digest(X/k)==h,k)
    proof=read(X/'late-plan/verified.json')
    require(proof['archive']==SAFE['archive-v1/seal.json']and proof['schedule']==SAFE['late-plan/schedule.json'],'metadata')
    plan=read(X/'late-plan/schedule.json')
    require(len(plan)==21 and plan['R45']['seed']==95007 and plan['M1']['cols']==[623],'schedule')
    return dict(validator=digest(HERE),references=SAFE,implementation=PIN,stages=sorted(plan))
def canonical(path):
    require(type(path)==str and path.isascii() and len(path)>0 and '\\' not in path,'canonical path')
    for s in path.split('/'):
        require(re.fullmatch(r'[A-Za-z0-9._+()-]+',s) and not s.endswith('.') and '..' not in s and '~'not in s,'ambiguous path')
        require(s.casefold()not in ('a','b','sync')or s in ('A','B','sync'),'ambiguous side')
def approved(key):
    canonical(key)
    require(not {i.casefold() for i in key.split('/')}.intersection(BLOCKED),'disallowed source')
    return BASE_APPROVED(key)
def body(path):
    canonical(path)
    require(path.startswith(ROOT),'external')
    tail=path[len(ROOT):]
    if tail in SAFE:return tail
    require(not {i.casefold() for i in tail.split('/')}.intersection(BLOCKED),'wrong archive')
    return None
def classify(path,s):
    if path in paths.PLAIN:return BASE_CLASS(path,s)
    if body(path):return 'train-spec'
    return BASE_CLASS(path,s)
def decode(path,s,old):
    if path in paths.PLAIN:return BASE(path,s,old)
    if path in old:
        canonical(path)
        # Existing independently sealed W/A controls can only name their prescribed training banks.
        return BASE(path,s,old)
    if body(path):return 'train-spec',path
    return BASE(path,s,old)
def matrix():
    sample={};before=collections.Counter()
    for s in 'AB':
        t='A'if s=='B'else'B'
        denied=['archive-supplement/'+s+'/state.pt','Archive-supplement/'+s+'/state.pt',
               'ARCHIVE-V1/'+s+'/state.pt','Archive-v1/seal.json','archive-v1/fake.pt','checks/tmp/'+s+'/weights.pt',
               'Checks/derive/'+s+'/weights.pt','portable-v1/'+s+'/state.pt','late-plan/plan.json','late-plan/Schedule.json',
               'head/'+t+'/state.pt','head/'+t.lower()+'/net.pt','head/'+s+'/../'+t+'/extra.json',
               'head/sync/'+t+'/state.pt','head//'+s+'/tape.bin','archive-supplement./'+s+'/state.pt',
               'head/'+s+'/x:stream','head/'+s+'/net.pt.','head/'+s+'/./tape.bin','head/'+s+'/a\\b.pt',
               'head/sync/'+s.lower()+'/sealed.json','historical-experience/bank.json','checks/training-ids.JSON']
        good={**{k:'train-spec'for k in SAFE},'head/'+s+'/key/state.pt':'material','head/sync/'+t+'/sealed.json':'sync',
              'head/registration.json':'identity','head/'+s+'/key/tape.bin':'material'}
        for p in denied+list(good):
            path=ROOT+p
            expect=good.get(p,'refused')
            try:old=BASE(path,s,{})[0]
            except ValueError:old='refused'
            if old!=expect:before[old+' vs '+expect]+=1
            try:new=decode(path,s,{})[0]
            except ValueError:new='refused'
            sample[s+' '+p]=(old,expect,new)
            require(new==expect,p)
    require(before['material vs refused'] and before['refused vs train-spec'],'fault not reproduced')
    return dict(previous=before,checks=sample)
def main(words):
    proof=evidence();bench=matrix()
    save(WHERE/'controls.json',dict(proof=proof,tests=bench))
    print(name(WHERE),len(bench['checks']),bench['previous'],flush=True)
    if words==['check']:return
    require(words,'endpoints')
    for w in words:approved(w.removesuffix('+'))
    seen=collections.defaultdict(set)
    def measured(path,side,data):
        cat=decode(path,side,data)
        try:before=BASE(path,side,data)
        except ValueError:before=('refused',None)
        seen[(path,side)].add((cat,before))
        return cat
    with patch.object(lineage,'OUT',WHERE),patch.object(lineage,'HERE',HERE),patch.object(lineage,'approved',approved),patch.object(lineage,'decode',measured):
        lineage.collect(words)
    diffs={};refs={}
    for (p,s),vals in sorted(seen.items()):
        for v,old in vals:
            if v!=old:
                require(v[0]=='train-spec'and p[len(ROOT):] in SAFE,'unexpected reclassification')
                diffs[s+' '+p]=[old,v]
            if v[0]=='train-spec':refs[p]=SAFE[p[len(ROOT):]]
    check=dict(proof=digest(WHERE/'controls.json'),endpoints=words,reads=sha(pack([(k,sorted(v))for k,v in sorted(seen.items())])),
        observed=len(seen),references=refs,differences=diffs,scope='unique (path, arm) keys in recorded input sets only')
    dst=WHERE/('paths-'+sha(pack(check))[:14]+'.json')
    save(dst,check);print(name(dst),len(seen),len(diffs),flush=True)
if __name__=='__main__':main(sys.argv[1:])
