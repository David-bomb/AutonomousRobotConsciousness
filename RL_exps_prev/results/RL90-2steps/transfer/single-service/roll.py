"""Terminal comparisons from a common first station and integrated trips from the start."""
import argparse
from collections import Counter
import json
from shared import HERE,MOVES,Status,legal,make_env,clone,stage,truth_kind,rows,encode,pair,wave
from options import select

def ride(row,ledger,configs,from_station,prefix_override=None):
    env=make_env(row)
    hist=(None,None)
    prefix=[]
    reference={}
    first=None
    second=None
    start=None
    if ledger:
        for step,s in enumerate(ledger["actions"]):
            v=env.view
            if truth_kind(env) and first is None:
                first=dict(kind=truth_kind(env),step=step,position=v.position,fuel=v.fuel,health=v.health,
                           df=v.fuel_distance,dr=v.repair_distance)
                start=clone(env),hist,list(prefix)
            if env.refuels and env.repairs and second is None:second=step
            reference[v,hist]=int(s)
            env.step(MOVES[int(s)]);hist=pair(v);prefix.append(int(s))
        ref=encode(env,prefix)
        assert ref["status"]==ledger["outcome"]
        ref.update(first=first,second=second,changes=[],before=0)
        if from_station and not start:
            return dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],reference=ref,results={c:ref for c in configs})
    else:
        ref=None
    if from_station and start:
        env,hist,prefix=start
    else:
        env=make_env(row);hist=(None,None);prefix=[];first=None;second=None
    if prefix_override is not None:
        assert ledger is None
        for symbol in prefix_override:
            v=env.view;a=int(symbol);env.step(MOVES[a]);hist=pair(v);prefix.append(a)
        assert truth_kind(env)=="F" and env.status is Status.RUNNING
    def base(v,h):
        key=v,h
        if key not in reference:reference[key]=int(wave().scores(v,h).argmax())
        return reference[key]
    names=list(configs)+( [] if ref else ["wave4"])
    outputs={}
    def run(e,h,acts,edits,names,fst,snd,before):
        while e.status is Status.RUNNING:
            v=e.view
            if truth_kind(e) and fst is None:
                fst=dict(kind=truth_kind(e),step=e.steps,position=v.position,fuel=v.fuel,health=v.health,
                         df=v.fuel_distance,dr=v.repair_distance)
            if e.refuels and e.repairs and snd is None:snd=e.steps
            own=base(v,h)
            trigger=stage(v) is not None and (not from_station or fst is not None)
            ext=False
            if any(name.startswith(("svc-","combined-","proof-","sealed")) for name in names):
                from contact import phase
                ext=phase(v) is not None and (not from_station or fst is not None)
            groups={}
            for name in names:
                a=own
                if name.startswith("svc-") and ext and legal(v).sum()>1:
                    if name.startswith("svc-goal"):
                        from service_goal import action as goal,preset
                        a=goal(preset(name),v,h,own)
                    else:
                        from renewal import action as renewal
                        a=renewal(name,v,h,own)
                elif (trigger or ext and name.startswith(("combined-","proof-","sealed"))) and name!="wave4" and not name.startswith("svc-") and legal(v).sum()>1:
                    if name in ("seek","exit","excursion","hybrid"):
                        a=select(name,v,h,own)
                    else:
                        from trained import action
                        a=action(name,v,h,own)
                groups.setdefault(a,[]).append(name)
            h=pair(v)
            if len(groups)>1:
                for a,subset in groups.items():
                    child=clone(e);child.step(MOVES[a])
                    extra=([e.steps,own,a],) if a!=own else ()
                    run(child,h,acts+[a],edits+list(extra),subset,fst,snd,before+int(a!=own and fst is None))
                return
            a=next(iter(groups))
            if a!=own:edits.append([e.steps,own,a]);before+=fst is None
            e.step(MOVES[a]);acts.append(a)
        trip=encode(e,acts);trip.update(first=fst,second=snd,changes=edits,before=before)
        outputs.update(dict.fromkeys(names,trip))
    run(env,hist,prefix,[],names,first,None if from_station else second,0)
    return dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],reference=ref or outputs.pop("wave4"),results=outputs)

def summary(data):
    if not data:return {}
    table={}
    for name in ["wave4",*data[0]["results"]]:
        c=Counter()
        for r in data:
            ref=r["reference"];t=ref if name=="wave4" else r["results"][name]
            win=t["status"]=="SUCCESS";base=ref["status"]=="SUCCESS";f=t["first"]
            c["success"]+=win;c["gain"]+=win and not base;c["loss"]+=base and not win
            kind=f["kind"] if f else "none"
            c[kind+"_first"]+=1;c[kind+"_first_success"]+=win
            c["direct_"+kind]+=win and t["second"] is None
            c["both"]+=t["second"] is not None;c["both_success"]+=win and t["second"] is not None
            c["before_contact_changes"]+=t["before"];c["edited_maps"]+=bool(t["changes"])
        table[name]=dict(c)
    return table

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("bank",choices=["fit","pick","large","seq","seq2","dev"]);ap.add_argument("output")
    ap.add_argument("n",type=int);ap.add_argument("--offset",type=int,default=0)
    ap.add_argument("--configs",nargs="+",required=True);ap.add_argument("--station",action="store_true")
    ap.add_argument("--matched",action="store_true")
    ap.add_argument("--reference",help="Previously physically replayed wave4 trip ledger for this same bank")
    args=ap.parse_args()
    bank,archive=rows(args.bank)
    if args.reference:
        for l in (HERE/args.reference).read_bytes().splitlines():
            r=json.loads(l);ref=r["reference"]
            archive[r["geometry"]]=dict(actions=ref["actions"],outcome=ref["status"])
    if args.matched:
        assert args.bank=="fit"
        selected=[]
        for kind in ("F","R"):
            for t in ("H1","H2","H3","H4"):
                group=[r for r in bank if r["tier"]==t and archive[r["geometry"]]["first_"+kind.lower()] is not None
                       and (archive[r["geometry"]]["first_"+("r" if kind=="F" else "f")] is None or
                            archive[r["geometry"]]["first_"+kind.lower()]<archive[r["geometry"]]["first_"+("r" if kind=="F" else "f")])]
                fail=[r for r in group if archive[r["geometry"]]["outcome"]!="SUCCESS"]
                ok=[r for r in group if archive[r["geometry"]]["outcome"]=="SUCCESS"]
                selected+=fail+ok[:max(4,2*len(fail))]
        keep={r["geometry"] for r in selected};bank=[r for r in bank if r["geometry"] in keep]
    out=HERE/args.output
    existing=[json.loads(l) for l in out.read_bytes().splitlines()] if out.exists() else []
    done={r["geometry"] for r in existing}
    with out.open("a",encoding="utf8") as writer:
        for row in bank[args.offset:args.offset+args.n]:
            if row["geometry"] in done:continue
            r=ride(row,archive.get(row["geometry"]),args.configs,args.station)
            writer.write(json.dumps(r,separators=(",",":"))+"\n");writer.flush();existing.append(r)
            if len(existing)%15==0:print(len(existing),{k:v['success'] for k,v in summary(existing).items()},flush=True)
    out.with_suffix(".summary.json").write_text(json.dumps(dict(maps=len(existing),configs=summary(existing)),indent=2))
