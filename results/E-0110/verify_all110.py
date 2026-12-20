from align110 import *
from restricted110 import parameter_set
def validate_trip(course,row,record):
    s=course.CourseRide(row)
    for i,c in enumerate(record["commands"],1):
        check(s.step(int(c))[1]==(i==record["steps"]),"Commands "+record["name"])
    result=s.record()
    check(all(record[k]==v for k,v in result.items()),(record["name"],{k:(record[k],v) for k,v in result.items() if record[k]!=v}))
def verify_online(e,tag,arm,home,reg,end):
    c=course_of(e,tag,arm)
    mask=reg["thresholds"]
    check(mask==sorted(map(int,end["points"])) and c.seed==reg["seed"] and digest(c.donor)==reg["parents"][name(c.donor)] and
        c.front==reg["sampler"] and c.row_hash==reg["rows"] and c.bank==reg["bank"],"Identity")
    cuts=end.get("actual",mask)
    store=Store(home/"generations",home.name,end["registration"],cuts,width=c.width)
    if "actual" in end:
        check(group_targets(tag)==reg['group_targets'] and arm in EXTRA and read(home/'budgets.json')==dict(groups=reg['group_targets'],commands=cuts,labels=mask),'Groups')
    head=store.recover()
    check(head.key==end["key"] and not store.rejected,"End")
    rng=random.Random(c.seed+1)
    g=s=u=0
    history={}
    pending=[]
    weights=[]
    flat=0
    counters=Counter()
    points={}
    for frame in store.frames:
        receipt=frame.receipt
        b=receipt["budget"]
        segment=lines(frame.folder/"groups.jsonl")
        for r in segment:
            t,k=c.q.next()
            g+=1
            check((t,k,g)==(r["task"],r["kind"],r["group"]),"Queue")
            rides=r["rides"]
            check(len(rides)==c.width and r["wins"]==sum(v["success"] for v in rides),"Width")
            if r["wins"]<c.width:c.q.weak.add(t)
            for x in rides:validate_trip(e.course,c.rows[t],x)
            lengths=[v["steps"] for v in rides]
            s+=sum(lengths)
            counters.update(trips=len(rides),wins=r["wins"])
            check(s==r["commands"] and r["accepted"]==e.obj.accepted(c.method,rides),"Totals")
            if c.mode=="decision":
                rng.getrandbits(52)
                seq=c.index[t]["prefix"]
                check(all(z["commands"].startswith(seq+str(i%8)) for i,z in enumerate(rides)),"Decision")
            if r["accepted"]:
                pending.extend(lengths)
                adv=e.obj.advantages([z["actual_return"] for z in rides],c.method,t,history)
                weights.extend(adv)
                counters.update(accepted=1,constant=int(not r["varying"]),zero_adv=int(not any(adv)))
            if pending and (len(pending)>=c.width*c.batch or s>=b):
                before=u
                if c.mode=="decision":
                    n=len(pending)//32
                    for _ in range(4):rng.shuffle(list(range(n)))
                    u+=4*math.ceil(n/4)
                elif c.mode=="pool":
                    for _ in range(2):
                        for part in e.partition([range(n) for n in pending],rng,len(pending)//4):
                            if not any(weights[i] for i,tok in part):flat+=1
                    weights=[]
                    u+=len(pending)//2
                else:
                    width=len(pending) if c.method=="gspo" else sum(pending)
                    for _ in range(2):rng.shuffle(list(range(width)))
                    u+=2*math.ceil(width/(4 if c.method=="gspo" else 48))
                pending=[]
                norms=r["fit"]["norms"]
                check(len(norms)==u-before and max(norms)==r["max_grad"] and all(math.isfinite(x) for x in norms),"Norms")
                counters.update(positive_norms=sum(x>0 for x in norms),zero_norms=sum(x==0 for x in norms))
            check(u==r["updates"],(tag,g,u,r["updates"]))
        check(not pending and frame.end==dict(groups=g,commands=s,updates=u),"Block")
        h=decode((frame.folder/"state.pt").read_bytes(),receipt)
        check(normalized(c.q)==h["queue"] and rng.getstate()==h["rng"]["shuffle"] and h["history"]==history,"Scheduler state")
        trainable=parameter_set(tag)
        stats=h['adam']['state']
        target=set(range(10)) if flat else trainable if u else set()
        check(set(stats)==target,'Adam parameters')
        for i,v in stats.items():
            check(int(v['step'])==(u if i in trainable else flat),(tag,i,u,flat))
            check(all(e.torch.isfinite(v[f]).all() for f in ('exp_avg','exp_avg_sq')),'finite')
            if i not in trainable:
                check(not v['exp_avg'].count_nonzero() and not v['exp_avg_sq'].count_nonzero(),'moments')
        if not g:initial=h['net']
        check(all(e.torch.equal(v,initial[n]) for i,(n,v) in enumerate(h['net'].items()) if i not in trainable),'Frozen weights')
        counters['flat']=flat
        if not g:check(fingerprint(dict(h["net"]))==fingerprint(dict(frozen(c.donor)["state"])) and not h["adam"]["state"],"Parent")
        if receipt["closed"]:
            pos=cuts.index(b)
            if "actual" in end:check(g==reg["group_targets"][pos] and u==2*g,'Update count')
            b=mask[pos]
            p=end["points"][str(b)]
            check(p["key"]==frame.key and p["prefix"]==frame.receipt["prefix"] and p["parts"]==frame.receipt["parts"],"Mismatch")
            points[b]=dict(key=frame.key,net=fingerprint(dict(h["net"])),counters=dict(counters),**frame.end)
    return dict(points=points,generations=len(store.frames))

def verify_student(e,k,a,home,reg,end):
    t=e.torch
    prev=end['registration']
    out={}
    for p,r in reg['parents'].items():
        f=chosen(p,a)
        check(name(f)==r['file'] and digest(f)==r['sha'],'Ancestor')
    previous_draws=b''
    for b in thresholds(k):
        folder=home/str(b)
        prev,st=fit110.verify(folder,end['registration'],prev,b)
        point=end['points'][str(b)]
        check(point['key']==prev and point['parts']=={n:fingerprint(x)for n,x in st.items()},'Snapshot')
        raw=(folder/'draws.bin').read_bytes()
        meta=reg['data']
        check(raw.startswith(previous_draws) and len(raw)==8*point['examples']==8*b*meta.get('batch',meta.get('rows',0)),'Batch')
        previous_draws=raw
        arr=np.frombuffer(raw,'<i8')
        history=np.frombuffer((folder/'metrics.bin').read_bytes(),'<f8').reshape(-1,2)
        check(len(history)==b and np.isfinite(history).all() and (b==0 or point['loss']==history[:,0].mean()),'Metrics')
        if b:
            check(arr.min()>=0 and arr.max()<meta.get('total',meta.get('rows',0)),'draws')
            if k in ('A47','S47','N49','U46'):
                check(np.all(arr.reshape(b,-1)==np.arange(meta['rows'])),'full')
            check(all(t.isfinite(v['exp_avg']).all() and t.isfinite(v['exp_avg_sq']).all()for v in st['adam']['state'].values()),'Adam')
        out[b]=dict(key=prev,net=fingerprint(dict(st['net'])),examples=point['examples'],updates=b,draws=sha(raw))
    check(prev==end['key'],'Last')
    return dict(points=out,generations=len(out))
def verify(e,label):
    home=BR/label
    end=read(home/"closed.json")
    reg=read(filesame(home/"registration.json",end["registration"]))
    tag,arm=label.split("-")
    check(reg["label"]==label and reg["profile"]==read(I/"registration.json")["environment"],"label")
    dst=Z/"verified"/(label+".json")
    if dst.exists():
        r=read(dst)
        check(r["driver"]==digest(Path(__file__)) and r["end"]==digest(home/"closed.json"),"Script")
        return
    for f,h in reg.get('sources',reg.get('source')).items():filesame(Z/f,h)
    if online(tag) and tag in nodes[nodes.index('R45'):] and arm in ARMS:
        rec=read(home/'mask-audit.json')
        check(rec['registration']==end['registration'] and rec['driver']==digest(Z/'restricted110.py'),'mask rule')
    check(reg['thresholds']==thresholds(tag) and reg['archive']==digest(SEAL),'Config')
    summary=(verify_student if not online(tag) else verify_online)(e,tag,arm,home,reg,end)
    devs={q["name"]:q for q in e.course.assess_rows("dev")}
    check(len(devs)==100 and set(devs)=={q["name"] for q in lines(oldfile(DEV))},"Dev")
    for b,x in summary["points"].items():
        p=end["points"][str(b)]
        frozen_at=Z/"frozen"/label/str(b)
        weights=frozen(filesame(frozen_at/"weights.pt",p["weights"]))
        check(x["net"]==fingerprint(weights["state"]),"Frozen weights")
        rides=read(filesame(frozen_at/"dev/rides.json",p["rides"]))
        check(len(rides)==100 and {z["name"] for z in rides}==devs.keys() and sum(z["success"] for z in rides)==p["dev"],"Dev outcomes")
        for r in rides:validate_trip(e.course,devs[r["name"]],r)
    bind(dst,dict(**summary,driver=digest(Path(__file__)),end=digest(home/"closed.json"),label=label))
    print("verified",label,summary["generations"],flush=True)
if __name__=='__main__':
    activate()
    e=runtime(setup())
    for k in nodes:
        for a in (*ARMS,*EXTRA):
            label=k+'-'+a
            if (BR/label/'closed.json').exists():verify(e,label)
