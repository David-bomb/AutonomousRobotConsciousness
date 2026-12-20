"""CPU-only independent replay of scheduler, commands, RNG and chain of complete optimizer states."""
from online109 import *
from inventory109 import tape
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
    store=Store(home/"generations",home.name,end["registration"],mask,width=c.width)
    head=store.recover()
    check(head.key==end["key"] and not store.rejected,"End")
    rng=random.Random(c.seed+1)
    g=s=u=0
    history={}
    pending=[]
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
                counters.update(accepted=1,constant=int(not r["varying"]),zero_adv=int(not any(adv)))
            if pending and (len(pending)>=c.width*c.batch or s>=b):
                before=u
                if c.mode=="decision":
                    n=len(pending)//32
                    for _ in range(4):rng.shuffle(list(range(n)))
                    u+=4*math.ceil(n/4)
                elif c.mode=="pool":
                    for _ in range(2):e.partition([range(n) for n in pending],rng,len(pending)//4)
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
        check(all(int(v["step"])==u for v in h["adam"]["state"].values()),"Adam")
        if not g:check(fingerprint(dict(h["net"]))==fingerprint(dict(frozen(c.donor)["state"])) and not h["adam"]["state"],"Parent")
        if receipt["closed"]:
            p=end["points"][str(b)]
            check(p["key"]==frame.key and p["prefix"]==frame.receipt["prefix"] and p["parts"]==frame.receipt["parts"],"Mismatch")
            points[b]=dict(key=frame.key,net=fingerprint(dict(h["net"])),counters=dict(counters),**frame.end)
    return dict(points=points,generations=len(store.frames))
def verify_student(e,tag,arm,home,reg,end):
    inputs=__import__("offline109").bank(tag,arm)
    check(reg["columns"]==__import__("offline109").tensors(inputs.data) and reg["table"]==sha(memoryview(inputs.table)) and
          reg["donor"]==digest(D/reg["source"]) and inputs.pair==reg["paired"] and inputs.native==reg["native"],"Inputs")
    rng=np.random.default_rng(SEED)
    prev=""
    pos=0
    h=hashlib.sha256()
    hits=Counter()
    points={}
    norms=0
    for b in sorted(map(int,end["points"])):
        p=end["points"][str(b)]
        folder=home/str(b)
        key=(folder/"COMMIT").read_text()
        r=read(filesame(folder/"receipt.json",key))
        check(r["previous"]==prev and r["registration"]==end["registration"] and r["start"]==pos and r["step"]==b and key==p["key"],"Step")
        prev=key
        st=frozen(filesame(folder/"state.pt",r["state"]))
        check({k:fingerprint(v) for k,v in st.items()}==r["parts"] and all(int(v["step"])==b for v in st["adam"]["state"].values()),"State")
        raw=filesame(folder/"draws.bin",r["draws"]).read_bytes()
        rows=np.frombuffer(raw,dtype="<i8").reshape(-1,96)
        stats=np.frombuffer(filesame(folder/"metrics.bin",r["stats"]).read_bytes(),dtype="<f8").reshape(-1,2)
        check(len(rows)==len(stats)==b-pos and np.isfinite(stats).all(),"Shape")
        norms+=int((stats[:,1]>0).sum())
        h.update(raw)
        for x in rows:
            check(np.array_equal(x,inputs.draw(rng,inputs.opts,None)),"Draws")
            if tag=="S38":hits.update(inputs.parents[j]["task"] for j in (x[-24:]-inputs.offset)//8)
        check(h.hexdigest()==p["draws"]==r["cumulative"] and st["rng"]==rng.bit_generator.state and dict(hits)==st["hits"],"RNG")
        points[b]=dict(key=key,net=fingerprint(dict(st["net"])),updates=b,positive_norms=norms,draws=h.hexdigest(),exposure=sum(hits.values()))
        pos=b
    check(end["key"]==prev and end["exposure"]==dict(hits),"Head")
    return dict(points=points,generations=len(points))
def verify(e,label):
    home=BR/label
    end=read(home/"closed.json")
    reg=read(filesame(home/"registration.json",end["registration"]))
    tag,arm=label.split("-")
    check(reg["label"]==label and reg["profile"]==read(I/"registration.json")["environment"],"label")
    dst=K/"checked"/(label+".json")
    if dst.exists():
        r=read(dst)
        check(r["driver"]==digest(Path(__file__)) and r["end"]==digest(home/"closed.json"),"Script")
        return
    summary=(verify_student if tag in ("S37","H29","S38") else verify_online)(e,tag,arm,home,reg,end)
    devs={q["name"]:q for q in e.course.assess_rows("dev")}
    check(len(devs)==100 and set(devs)=={q["name"] for q in lines(oldfile(DEV))},"Dev")
    for b,x in summary["points"].items():
        p=end["points"][str(b)]
        frozen_at=K/"frozen"/label/str(b)
        weights=frozen(filesame(frozen_at/"weights.pt",p["weights"]))
        check(x["net"]==fingerprint(weights["state"]),"Frozen weights")
        rides=read(filesame(frozen_at/"dev/rides.json",p["rides"]))
        check(len(rides)==100 and {z["name"] for z in rides}==devs.keys() and sum(z["success"] for z in rides)==p["dev"],"Dev outcomes")
        for r in rides:validate_trip(e.course,devs[r["name"]],r)
    bind(dst,dict(**summary,driver=digest(Path(__file__)),end=digest(home/"closed.json"),label=label))
    print("verified",label,summary["generations"],flush=True)
def main():
    e=runtime(setup())
    for tag in sys.argv[1:]:
        if tag=="ready":
            for p in sorted(BR.glob("*/closed.json")):verify(e,p.parent.name)
        else:verify(e,tag)
if __name__=="__main__":main()
