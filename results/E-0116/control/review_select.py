"""Independent E-0116 selection verifier. No evaluation or cross-lane access.

The CLI binds a complete ordered monitor inventory, external support gates and
the entire prefix of approved slates. Only one new nomination record can be
written per window, including a recorded refusal to nominate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import re
import sys
import types

CONTROL = Path(__file__).absolute().parent
P13 = "9678d533d68a4e69cbeef26543708b32e74406ef64b4a30cca27116281ec12ab"
C13 = "90585b4119177b4bfdf9b3e20772f73f67b668319fe774b561c9397e6e900b7f"
TEMPLATES = {
    "launch.py": "dd0381033d13403137a08dea5116530815b7c287c6528877298654d3ef74d168",
    "testscore115.py": "495adc847d788edd6adef020d1db980c02e9b18d82cfdcee560c34e7f54399e7",
    "select115.py": "53982be3250e85167f34dea5466f871529e292f38286d130a2f91d98406d59b4",
    "evaluate115.py": "b33a808f1e91de549d2e34433c6330c353611ad8990a22a3d688d61234f2c77b"
}


def reviewer():
    src = CONTROL/"review_pairs.py"
    if src.resolve()!=src or src.stat().st_nlink!=1 or any(x.is_symlink() or x.is_junction()
                                                            for x in (src,*src.parents)):
        raise ValueError("checker path")
    data = src.read_bytes()
    if hashlib.sha256(data).hexdigest()!=C13:
        raise ValueError("pair checker mismatch")
    mod = types.ModuleType("review_pairs")
    mod.__file__ = str(src)
    exec(compile(data,str(src),"exec"),mod.__dict__)
    return mod


pr = reviewer()
b,cc,pc = pr.b,pr.cc,pr.pc
need,same,sha,pack = pr.need,pr.same,pr.sha,pr.pack
ORDER,WINDOWS = pr.ORDER,pr.WINDOWS
AUDITOR = types.SimpleNamespace(checker=C13)
STAGES = (("k-pair",),)+WINDOWS[1:]


def render(name,data,checker):
    need(name in TEMPLATES and b.digest(data)==TEMPLATES[name],"template SHA")
    mark = b"[[SELCHECK]]"
    need(data.count(mark)==int(name=="evaluate115.py") and b.is_sha(checker),"placeholder")
    return data.replace(mark,checker.encode("ascii"))


def frozen(work,pin,checker):
    need(b.ROOT.name=="E-0116" and CONTROL==b.ROOT/"control" and work.name in ("alpha","beta")
         and work==b.ROOT/"exec"/work.name,"workspace")
    need(b.is_sha(checker) and b.is_sha(pin) and b.digest(b.raw(Path(__file__).absolute()))==checker,
         "reviewer identity")
    for rev,expected in (("r010",pc.COURSE),("r011",pc.PRACTICE),("r012",pr.CURRICULUM),("r013",P13)):
        pc.pin(work,rev,expected)
    b.raw(CONTROL/"review_stage.py",pc.STAGE)
    b.raw(CONTROL/"review_choice.py",pc.CHOICE)
    base = json.loads(b.raw(work/"code/r013/pin.json",P13))["files"]
    need(len(base)==51 and set(base).intersection(TEMPLATES)=={"launch.py"},"code ancestry")
    table = dict(base)
    source = CONTROL/"sources/r014-draft"
    need({p.name for p in b.path(source).iterdir()}==set(TEMPLATES),"draft inventory")
    for name in TEMPLATES:
        table[name] = b.digest(render(name,b.raw(source/name),checker))
    folder = b.path(CONTROL/"frozen/r014")
    need(len(table)==54 and {p.relative_to(folder).as_posix() for p in folder.rglob("*")
         if b.path(p).is_file()}==set(table)|{"pin.json"},"frozen inventory")
    same(json.loads(b.raw(folder/"pin.json",pin)),dict(rev="r014",files=table),"derived manifest")
    for name,h in table.items():
        b.raw(folder/name,h)
    pc.pin(work,"r014",pin)
    same(json.loads(b.raw(work/"code/r014/recipe.json"))["windows"],WINDOWS,"window order")


def eligible_ids(k,report):
    expected = ({"k1"},{"k1","k2"},{"k2","uniform","margin"},
                {"k2","k3","margin","mix-k3","mix-margin"})[k]
    pairs = report["contrasts"]
    need(set(pairs)==expected,"missing control or wrong contrast class")
    for group in [report["ordinary"],*pairs.values()]:
        need(type(group) is list and all(type(i) is int and 0<=i<900 for i in group)
             and group==sorted(set(group)),"unsorted or repeated support")
    if k==3:
        for name in ("k3","margin"):
            need(set(pairs["mix-"+name])<=set(pairs[name]),"unknown mixed card")
    enough = len(report["ordinary"])>=32 and min(map(len,pairs.values()))>=16
    need(report["eligible"] is enough and (k or enough),"inconsistent threshold or missing baseline")
    return enough


def support(work,k,seal):
    name = "support-"+str(k)
    gate = pr.prior(work,AUDITOR,name,seal)
    row = b.record(work/"runs"/name/"support.json",gate["support"])
    enabled = eligible_ids(k,row)
    start,root,entry = pr.release(work,AUDITOR,k,gate["selection"])
    inputs = gate["inputs"]
    order = pr.names(k,start.get("reuse",False))
    need(len(inputs)==len(order)==len(set(inputs)),"bank references")
    for key,h in zip(order,inputs,strict=True):
        bank = pr.prior(work,AUDITOR,"bank-"+key,h)
        origin = pr.PHASE[key][0]
        src = pr.prior(work,AUDITOR,"start-"+str(origin),bank["selection"])
        same((bank["window"],bank["parent"],bank["learn"]),(origin,src["parent"],pc.LEARN),"bank source")
        need(b.is_sha(bank["registration"]) and b.is_sha(bank["evidence"]),"bank receipts")
        if origin==k:
            same(bank["selection"],gate["selection"],"local source")
        if k==3 and key=="r2":
            need(start["reuse"] and bank["selection"]==start["prior"] and
                 bank["parent"]==start["parent"],"reuse mismatch")
    same(row,dict(arm=name,code=P13,seed=pr.SEED,checker=C13,learn=pc.LEARN,inputs=inputs,
                  parent=start["parent"],permit=gate["selection"],window=k,
                  eligible=enabled,ordinary=row["ordinary"],contrasts=row["contrasts"]),"support report")
    same(gate,dict(**pr.bound(work,AUDITOR,name),selection=row["permit"],inputs=inputs,
                   parent=start["parent"],window=k,support=sha(row),eligible=enabled,
                   ordinary=len(row["ordinary"]),sizes={t:len(ids) for t,ids in row["contrasts"].items()}),
         "support verdict")
    return start,gate


def inventory(k,enabled):
    need(1<=k<=3 and len(enabled)==k+1 and enabled[0] is True and
         all(type(x) is bool for x in enabled),"window coverage")
    return [arm for i,on in enumerate(enabled) if on for arm in STAGES[i]]


def score(m,name):
    return [-m["wins"],-m["reward"],m["bumps"],m["steps"],ORDER.index(name)+1]


def candidate(work,arm,digest,grant):
    proof,rank,found = pr.monitor(work,AUDITOR,arm,digest)
    need(digest==found,"result hash")
    gate = pr.prior(work,AUDITOR,arm,proof["gate"])
    same((gate["release"],gate["selection"],gate["inputs"],gate["source"]),
         (sha(grant),grant["selection"],grant["inputs"],grant["parent"]),"training evidence")
    d = work/"measures"/arm/"native"
    result = b.record(d/"result.json",digest)
    lock = b.record(d/"lock.json",result["token"])
    rows = pr.decode(d/"rides.z",result["tape"])
    stats = result["metrics"]
    keys = [(r["source"],r["task"]) for r in rows]
    wins = [r["source"] for r in rows if r["ride"]["success"]]
    need(keys==sorted(keys) and len(wins)==stats["wins"] and
         math.fsum(r["ride"]["actual_return"] for r in rows)==stats["reward"],"reward comparison")
    same(score(stats,arm),rank,"ordinal key")
    return dict(arm=arm,proof=proof,metrics=stats,ordinal=rank[-1],hash=digest,tape=result["tape"],
                rank=rank,tasks=lock["tasks"],names=sha(keys),wins=wins)


def order_rows(k,rows,enabled):
    expected = inventory(k,enabled)
    same([r["arm"] for r in rows],expected,"all required controls in ordinal order")
    need(len({r["hash"] for r in rows})==len(rows),"duplicate result")
    need(len({(r["names"],r["tasks"]) for r in rows})==1,"different monitor sets")
    need(rows[0]["proof"]["architecture"] in ("d4","direction") and
         all(r["proof"]["architecture"]==rows[0]["proof"]["architecture"] for r in rows),
         "architecture across candidates")
    identities = set()
    for r in rows:
        identity = (r["proof"]["architecture"],r["proof"]["model"])
        need(identity not in identities,"previously represented policy")
        identities.add(identity)
        same((r["ordinal"],r["rank"],r["arm"]),
             (ORDER.index(r["arm"])+1,score(r["metrics"],r["arm"]),r["proof"]["arm"]),"ranking key")
    return sorted(rows,key=lambda r:tuple(r["rank"]))


def decision(k,rows,enabled,supports,previous,pin):
    ranking = order_rows(k,rows,enabled)
    incumbent = min((r for r in ranking if r["arm"] not in WINDOWS[k]),key=lambda r:r["rank"])
    need((previous=="-" if k==1 else b.is_sha(previous)) and
         len(supports)==k+1 and all(map(b.is_sha,supports)) and len(set(supports))==k+1,
         "previous window or support")
    if k==3:
        need(incumbent["arm"]!="k-pair" and incumbent["rank"]<rows[0]["rank"],"W3 unavailable")
    leader = ranking[0]
    nominate = k==1 or (enabled[k] and leader["arm"] in WINDOWS[k] and leader["rank"]<incumbent["rank"])
    return dict(code=pin,seed=pr.SEED,window=k,ranking=ranking,selected=leader["proof"],
                prior=previous,monitor=leader["hash"],nominate=nominate,support=supports)


def marker(lane,slate,pin,checker,prior):
    proof = slate["selected"]
    ranking = slate["ranking"]
    k = slate["window"]
    need((prior=="-" if k==1 else b.is_sha(prior)) and proof==ranking[0]["proof"] and
         slate["monitor"]==ranking[0]["hash"],"nomination identity")
    names = [r["hash"] for r in sorted(ranking,key=lambda r:r["ordinal"])]
    return dict(lane=lane,arm=proof["arm"],index=1,ordinal=ranking[0]["ordinal"],
                model=proof["model"],gate=proof["gate"],monitor=slate["monitor"],
                ranking_sha=sha(ranking),ordered_results=names,reviewer_sha=checker,
                code=pin,verdict="pass",window=k,slate=sha(slate),prior=prior,
                nominate=slate["nominate"],support=slate["support"])


def path_for(work,k):
    return b.path(work/"gates"/("nomination-"+str(k))/"0001.json")


def access(work,k,pin,digest,rows,supports,prev):
    folder = b.path(work/"access/select")
    files = [p for p in folder.glob("*.json") if b.record(p)["args"][:1]==[str(k)]]
    need(len(files)==1,"one selection attempt")
    rec = b.record(files[0])
    expected = [str(k),",".join(r["hash"] for r in rows),prev,",".join(supports)]
    pr.subset(rec,dict(args=expected,role="select",code=pin,completed=True),"selection request")
    prefix = work.relative_to(b.ROOT.parents[1]).as_posix()+"/"
    temp, = rec["written"]
    need(re.fullmatch(re.escape(prefix)+r"slates/[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}\.part",temp) is not None,
         "unexpected selection write")
    need(not os.path.lexists(b.ROOT.parents[1]/temp),"unpublished temporary")
    token = "slates/w"+str(k)+".json"
    paths = {temp,prefix+token}
    if k>1:
        paths.add(prefix+"slates/w"+str(k-1)+".json")
    necessary = set(paths)
    roots = [prefix+"code/r014/"]
    for row in rows:
        name = row["arm"]
        roots.append(prefix+"runs/"+name+"/")
        necessary.add(prefix+"runs/"+name+"/registration.json")
        necessary.add(prefix+"gates/"+name+"/0001.json")
        for part in ("result.json","lock.json","rides.z"):
            necessary.add(prefix+"measures/"+name+"/native/"+part)
    for i in range(k+1):
        necessary.add(prefix+"runs/support-"+str(i)+"/support.json")
        necessary.add(prefix+"gates/support-"+str(i)+"/0001.json")
    opened = set(rec["opened"])
    need(necessary<=opened and all(p in necessary or p.startswith(tuple(roots)) for p in opened)
         and all(".." not in p.split("/") for p in opened),"selection read set")
    b.raw(work/token,digest)


def check_start(k,start,grant,history,prior_gate,baseline,pin,checker,prior_start):
    if k==0:
        need(start["parent"]["arm"]=="i-ordered","curriculum start")
        return
    if k==1:
        same((start["parent"],start["result"]),(baseline["proof"],baseline["hash"]),"K1 parent")
        return
    previous = history[-1]
    reuse = k==3 and previous["selected"]==history[-2]["selected"]
    same((start["pin14"],start["checker14"],start["slate"],start["decision"],start["parent"],
          start["result"],start["prior"],start["reuse"]),
         (pin,checker,sha(previous),prior_gate,previous["selected"],previous["monitor"],
          prior_start if k==3 else "-",reuse),"window parent and binding")
    if k==3:
        need(grant["parent"]["arm"]!="k-pair","no reason for a third window")


def audit(work,k,digests,prior_slate,prior_gate,supports,slate_sha,pin,checker):
    need(k in (1,2,3) and b.is_sha(slate_sha) and all(map(b.is_sha,digests)) and
         (prior_slate==prior_gate=="-" if k==1 else b.is_sha(prior_slate) and b.is_sha(prior_gate)),
         "external selection anchors")
    need(len(supports)==k+1 and all(map(b.is_sha,supports)),"support digests")
    pairs = [support(work,i,h) for i,h in enumerate(supports)]
    enabled = [gate["eligible"] for start,gate in pairs]
    required = inventory(k,enabled)
    need(len(required)==len(digests),"monitor controls")
    ranked = [candidate(work,arm,h,pairs[pr.stage(arm)][1]) for arm,h in zip(required,digests,strict=True)]
    history = []
    previous = signed = "-"
    for i,(start,grant) in enumerate(pairs):
        check_start(i,start,grant,history,signed,ranked[0],pin,checker,
                    pairs[2][1]["selection"] if i==3 else "-")
        if not i:
            continue
        if i==k:
            same((previous,signed),(prior_slate,prior_gate),"previous external decision")
        subset = [r for r in ranked if pr.stage(r["arm"])<=i]
        doc = decision(i,subset,enabled[:i+1],supports[:i+1],previous,pin)
        current = sha(doc)
        same(b.record(work/"slates"/("w"+str(i)+".json"),current),doc,"recalculated standings")
        access(work,i,pin,current,subset,supports[:i+1],previous)
        verdict = marker(work.name,doc,pin,checker,signed)
        if i<k:
            same(b.record(path_for(work,i),sha(verdict)),verdict,"preceding permit")
        history.append(doc)
        previous,signed = current,sha(verdict)
    need(previous==slate_sha,"current external slate")
    return verdict,history[-1],pairs


def verify_parent(work,window_prev,slate_sha,permit_sha,pin14,checker14,pin13,checker13):
    """Read-only API for start-2 and start-3. Rebuild every earlier decision."""
    same((pin13,checker13),(P13,C13),"paired versions")
    k = window_prev
    need(k in (1,2) and b.is_sha(slate_sha) and b.is_sha(permit_sha),"parent decision")
    frozen(work,pin14,checker14)
    permit = b.record(path_for(work,k),permit_sha)
    slate = b.record(work/"slates"/("w"+str(k)+".json"),slate_sha)
    expected,decision_doc,pairs = audit(work,k,permit["ordered_results"],slate["prior"],
                                       permit["prior"],permit["support"],slate_sha,pin14,checker14)
    same(permit,expected,"authorized parent")
    ordered = sorted(decision_doc["ranking"],key=lambda r:r["ordinal"])
    if k==2:
        need(decision_doc["ranking"][0]["rank"]<ordered[0]["rank"],"W3 threshold")
    return dict(parent=decision_doc["selected"],ordinal=expected["ordinal"],
                prior="-" if k==1 else pairs[2][1]["selection"],
                results=[[q["arm"],q["hash"]] for q in ordered])


def synthetic():
    import copy
    failures = []
    def bad(label,func,*args):
        try:
            func(*args)
        except (ValueError,TypeError):
            failures.append(label)
        else:
            raise ValueError("missed alteration "+label)

    def construct(name,wins=20,total=19.9,hits=12,n=600):
        stats = dict(wins=wins,reward=total,bumps=hits,steps=n)
        proof = dict(arm=name,model=sha(name),gate=sha([name]),architecture="d4")
        return dict(arm=name,metrics=stats,proof=proof,rank=score(stats,name),ordinal=ORDER.index(name)+1,
                    hash=sha([name,"out"]),tasks=sha("same tasks"),names=sha("same names"))
    hs = [sha(i) for i in range(4)]
    seed = sha("frozen")
    k1 = construct("k-pair")
    part1 = [k1]+[construct(name) for name in WINDOWS[1]]
    def window1(seq):
        return decision(1,seq,[True,True],hs[:2],"-",seed)
    doc = window1(part1)
    need(doc["selected"]==k1["proof"] and doc["nominate"],"ties favor earlier number")
    positive = []
    for q in (construct("old8",21,19.),construct("old8",20,math.nextafter(19.9,math.inf)),
              construct("old8",20,19.9,11,620),construct("old8",20,19.9,12,599)):
        out = window1([k1,q,*part1[2:]])
        need(out["nominate"] and out["selected"]==q["proof"],"strict promotion")
        positive.append(out)
    lesser = construct("old8",20,math.nextafter(19.9,-math.inf),0,100)
    need(window1([k1,lesser,*part1[2:]])["selected"]==k1["proof"],"sum before cost")
    claim = marker("alpha",positive[0],seed,C13,"-")
    need(claim["ordinal"]==8 and claim["nominate"] and claim["slate"]==sha(positive[0]),"permit")
    bad("missing baseline",window1,part1[1:])
    bad("missing control",window1,part1[:-1])
    bad("extra control",window1,part1+[construct("margin8")])
    bad("reordered",window1,[part1[1],part1[0],*part1[2:]])
    bad("unexpected final",marker,"alpha",doc,seed,C13,sha("prior"))
    for field in ("ordinal","rank","tasks","hash","model"):
        seq = copy.deepcopy(part1)
        if field=="rank":
            seq[1]["rank"][1] -= .1
        elif field=="model":
            seq[1]["proof"]["model"] = seq[0]["proof"]["model"]
        else:
            seq[1][field] = sha("different") if field=="tasks" else seq[0][field]
        bad(field,window1,seq)
    for field,value in (("nominate",False),("monitor",part1[1]["hash"]),("prior",seed),
                        ("selected",part1[1]["proof"]),("support",hs[1:3]),
                        ("ranking",list(reversed(part1)))):
        bad("forged "+field,same,dict(doc,**{field:value}),window1(part1),"independent recomputation")
    row = dict(ordinary=list(range(32)),contrasts={k:list(range(16)) for k in ("k1","k2")},eligible=True)
    need(eligible_ids(1,row),"boundary")
    short = dict(row,ordinary=list(range(31)),eligible=False)
    need(not eligible_ids(1,short),"skip on 31")
    bad("early nomination",eligible_ids,1,dict(short,eligible=True))
    bad("forgotten pool",eligible_ids,1,dict(row,contrasts={"k1":list(range(16))}))
    bad("duplicate support",eligible_ids,1,dict(row,ordinary=list(range(31))+[30]))
    bad("no K1",eligible_ids,0,dict(short,contrasts={"k1":list(range(16))}))
    skipped = decision(1,[k1],[True,False],hs[:2],"-",seed)
    need(skipped["nominate"] and skipped["selected"]==k1["proof"],"omitted first window")
    bad("nominee after skip",decision,1,part1,[True,False],hs[:2],"-",seed)
    second = [k1]+[construct(x,21,20.) for x in WINDOWS[2]]
    leader = decision(2,second,[True,False,True],hs[:3],sha(skipped),seed)
    need(leader["nominate"] and leader["selected"]["arm"]=="control8","prior window skipped")
    bad("missing previous",decision,2,second,[True,False,True],hs[:3],"-",seed)
    bad("incomplete supports",decision,2,second,[True,False,True],hs[:2],sha(skipped),seed)
    bad("no W3",decision,3,[k1],[True,False,False,False],hs,sha(skipped),seed)
    last = decision(3,second,[True,False,True,False],hs,sha(leader),seed)
    need(not last["nominate"] and last["selected"]==leader["selected"],"W3 support skip")
    bad("premature W3",check_start,1,{"parent":leader["selected"],"result":seed},
        {},[],"-",k1,seed,C13,"-")
    bad("replaced manifest",render,"select115.py",b"new",C13)
    # Rejected omissions, false nominations and the strict improvement rule for later windows.
    sole = marker("alpha",skipped,seed,C13,"-")
    need(sole["nominate"] and sole["ordinal"]==7 and sole["arm"]=="k-pair" and
         sole["ordered_results"]==[k1["hash"]],"K1-only nomination")
    idle2 = decision(2,part1,[True,True,False],hs[:3],sha(doc),seed)
    need(not idle2["nominate"] and idle2["selected"]==k1["proof"],"W2 skipped")
    tie2 = decision(2,part1+[construct(a) for a in WINDOWS[2]],
                    [True,True,True],hs[:3],sha(doc),seed)
    need(not tie2["nominate"] and tie2["selected"]==k1["proof"],"W2 tie")
    for value,improves in ((19.9,False),(math.nextafter(19.9,math.inf),True),
                           (math.nextafter(19.9,-math.inf),False)):
        diff = [construct("control8",20,value),construct("uniform8"),construct("margin8")]
        u = decision(2,part1+diff,[True,True,True],hs[:3],sha(doc),seed)
        need(u["nominate"] is improves,"adjacent sums")
    first = [k1,construct("old8",21,20.),construct("fresh8")]
    second_skip = decision(2,first,[True,True,False],hs[:3],sha(positive[0]),seed)
    extras = [construct(name) for name in WINDOWS[3]]
    third = decision(3,first+extras,[True,True,False,True],hs,sha(second_skip),seed)
    need(not third["nominate"] and third["selected"]==first[1]["proof"],"W1 improvement opens W3")
    promoted = decision(3,first+extras[:-1]+[construct("slow8",23,22.)],
                        [True,True,False,True],hs,sha(second_skip),seed)
    need(promoted["nominate"] and promoted["selected"]["arm"]=="slow8" and
         promoted["ranking"][0]["ordinal"]==17,"slow mixture promotion")
    bad("missing slow control",decision,3,first+extras[:-1],[True,True,False,True],hs,sha(second_skip),seed)
    bad("missing mix control",decision,3,first+extras[:-2]+extras[-1:],[True,True,False,True],
        hs,sha(second_skip),seed)
    bad("third after baseline",decision,3,part1+extras,[True,True,False,True],hs,sha(idle2),seed)
    bad("same policy",order_rows,1,[k1,dict(part1[1],proof=dict(part1[1]["proof"],
        model=k1["proof"]["model"])),part1[2]],[True,True])
    bad("wrong family",order_rows,1,[k1,dict(part1[1],proof=dict(part1[1]["proof"],
        architecture="direction")),part1[2]],[True,True])
    bad("false #7 veto",same,dict(skipped,nominate=False),decision(1,[k1],[True,False],hs[:2],"-",seed),
        "W1 nomination")
    bad("forged W2",same,dict(idle2,nominate=True),decision(2,part1,[True,True,False],hs[:3],sha(doc),seed),
        "W2 nomination")
    print("SYNTHETIC",len(positive),"promotions",len(failures),"rejections",sha(failures),sha(last))


def main():
    need(sys.flags.isolated and sys.flags.dont_write_bytecode,"run with -I -B")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if sys.argv[1:]==["--synthetic"]:
        synthetic()
        return
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("command",choices=("select",))
    cli.add_argument("lane",choices=("alpha","beta"))
    cli.add_argument("pin")
    cli.add_argument("checker")
    cli.add_argument("window",choices=("1","2","3"))
    cli.add_argument("results")
    cli.add_argument("previous")
    cli.add_argument("prior")
    cli.add_argument("supports")
    cli.add_argument("slate")
    cli.add_argument("--publish",action="store_true")
    args = cli.parse_args()
    k = int(args.window)
    work = b.path(b.ROOT/"exec"/args.lane)
    frozen(work,args.pin,args.checker)
    dest = path_for(work,k)
    if args.publish:
        need(not os.path.lexists(dest),"prior nomination")
    mark,record,_ = audit(work,k,args.results.split(","),args.previous,args.prior,args.supports.split(","),
                          args.slate,args.pin,args.checker)
    if args.publish:
        b.raw(Path(__file__).absolute(),args.checker)
        b.raw(CONTROL/"review_pairs.py",C13)
        b.publish(dest,pack(mark))
    print("APPROVED" if args.publish else "VERIFIED",sha(mark),mark["arm"],
          "NOMINATED" if mark["nominate"] else "NO_IMPROVEMENT",
          pack(record["ranking"][0]["rank"]).decode(),flush=True)


if __name__=="__main__":
    main()
