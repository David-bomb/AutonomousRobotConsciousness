"""M-02. Pairwise skill transfer. Only observed supervised prefixes on train. No counterfactual dev actions."""
from online112 import *
TAGS=['R48','U46','RN49','E50','M1']
DEST=X/'handoff'
def take():
    folder=e(111)/'service/archive'
    spec=read(folder/'verified.json');require(digest(folder/'selected.json')==spec['selection'],'training sample')
    selected=read(folder/'selected.json')
    x=read(F/'service-skills-v1/train.json');rows=[a for g in x.values() for a in g]
    native=[];states=[];commands=[];positions=[]
    for item in selected:
        r=rows[item['parent']];original=item['ride']
        require(r['name']==original['name'] and 'train' in r['name'],'map')
        native.append(r);positions.append(len(states))
        walk=course.CourseRide(r)
        for act in original['commands']:
            states.append(observation(walk.view()));commands.append(int(act));walk.step(int(act))
        require(walk.record()==original and len(item['changes'])==2,'training tape')
    return selected,native,states,commands,positions
def greedy(net,rows):
    records=[]
    with torch.inference_mode():
        for i in range(0,len(rows),32):
            active=[course.CourseRide(r) for r in rows[i:i+32]]
            cache={}
            while active:
                views=[r.view() for r in active];fresh=list(dict.fromkeys(v for v in views if v not in cache))
                if fresh:cache.update(zip(fresh,net(*batch([observation(v) for v in fresh],'cpu')).argmax(1).tolist()))
                rem=[]
                for v,r in zip(views,active):
                    if r.step(cache[v])[1]:records.append(r.record())
                    else:rem.append(r)
                active=rem
    return {r['name']:r for r in records}
def first(a,b):
    return next((i+1 for i,(l,r) in enumerate(zip(a,b)) if l!=r),None if a==b else min(len(a),len(b))+1)
def analyze(nets,dest,dev,selected,rows,states,command,offset):
    scores={};targets={};outcomes={}
    for tag in TAGS:
        model=nets[tag].cpu().eval()
        with torch.inference_mode():
            q=torch.cat([model(*batch(states[j:j+32],'cpu')) for j in range(0,len(states),32)])
        runs=greedy(model,rows);outcomes[tag]=runs
        out=[];counts=Counter()
        for row,i,r in zip(selected,offset,rows):
            n=row['ride']['steps'];gold=command[i:i+n];a,b=row['changes'];z=q[i:i+n];act=z.argmax(1).tolist()
            A=act[a]==gold[a];B=act[b]==gold[b]
            chosen=runs[r['name']]
            errors=[j for j in range(n) if act[j]!=gold[j]]
            if tag=='R48':require(errors==[a,b],'target annotation drift')
            disagreement=first(gold,list(map(int,chosen['commands'])))
            require((errors[0]+1 if errors else None)==disagreement,('offline vs rollout',r['name'],errors[:2],disagreement))
            good=dict(first=A,second=B,both=A and B,whole=not errors,success=chosen['success'],
                first_start=a==0,passed_first=disagreement is None or disagreement>a+1,
                reaches_second_prefix=disagreement is None or disagreement>=b+1,
                second_off_prefix=B and disagreement is not None and disagreement<b+1)
            counts.update(good)
            out.append(dict(id=r['name'],targets=[a+1,b+1],gold=[gold[a],gold[b]],selected=[act[a],act[b]],first_difference=disagreement,
                margin=[float(z[j,gold[j]]-torch.cat([z[j,:gold[j]],z[j,gold[j]+1:]]).max()) for j in (a,b)],**good))
        targets[tag]=out
        scores[tag]=dict(n=len(rows),accuracy=dict(counts),rollouts=save(dest/(tag+'-train.json'),runs),targets=save(dest/(tag+'-actions.json'),out))
    transfer={}
    for tag in TAGS:
        breakdown=Counter()
        for t,s in zip(targets['U46'],targets[tag]):
            for k,idx in [('first',0),('second',1)]:
                label=('teacher_yes' if t[k] else 'teacher_no')+('_student_yes' if s[k] else '_student_no')
                breakdown[k+'_'+label]+=1
                if t[k] and not s[k] and (s['first_difference'] or 100000)<s['targets'][idx]:
                    breakdown[k+'_lost_before_prefix']+=1
        transfer[tag]=dict(breakdown)
    comparisons={}
    for left,right in [('R48','U46'),('U46','RN49'),('U46','E50'),('U46','M1'),('RN49','E50'),('E50','M1')]:
        report=compare(dev[left],dev[right]);detail=[x for x in report['maps'] if x['skill']=='detour']
        comparisons[left+'-'+right]=dict(detail=detail,**{k:v for k,v in report.items() if k!='maps'})
        save(dest/(left+'-'+right+'.json'),report)
    report=dict(scores=scores,transfer=transfer,paired=comparisons)
    save(dest/'report.json',report)
    print({k:v['accuracy'] for k,v in scores.items()})
    return report
def main():
    require((A/'seal.json').exists(),'verified archive')
    torch.set_num_threads(1)
    net={};dev={};m=verify_archive()
    reg=dict(archive=digest(A/'seal.json'),evidence=digest(X/'archive-evidence/seal.json'),device='CPU',inputs={},tags=TAGS,code=seal_code([Path(__file__),X/'online112.py']))
    for t in TAGS:
        p=checked_index()[t]
        pp=p.parent/'dev/rides.json'
        require(digest(pp)==m[name(pp)]['sha256'],'dev record')
        reg['inputs'][t]=dict(weight=digest(p),dev=digest(pp))
        net[t]=Navigator().requires_grad_(False);net[t].load_state_dict(archival(t))
        dev[t]=read(pp)
    save(DEST/'registration.json',reg)
    analyze(net,DEST,dev,*take())
if __name__=='__main__':main()
