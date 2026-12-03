"""Split the already observed oracle-road effect using current public motion degree."""
import argparse
from collections import Counter
from common import (BANK, RUN, BlindView, Encoder, MOVES, Status, admitted, append, env, json,
                    output, read, sha, split, tensors, torch, write)
from factorial import KnownRoads
from native import warm


ANCHORS = {
    "p": "28c1f32e249f468196b37c552aa9973e19e13937c701b5b1213428445c423109",
    "t": "e763c4e08cfee98e932fb337f32e8449ba24aa0ea7acbb45f6f0ce6c8c095ea6",
}
MODES = ("none","junction-only","corridor-only","all")


def degree(view):
    return sum("#" not in (view.window[1+dy][1+dx],view.window[1][1+dx],view.window[1+dy][1])
               for dx,dy in (m.value for m in MOVES))


def ride(model,row,mode):
    scene = env(row)
    encoder = Encoder(model.source)
    teacher = KnownRoads(scene.level.grid)
    moves,public_tape,oracle_tape,degrees = [],[],[],[]
    reversals = Counter()
    disagreements = Counter()
    with torch.no_grad():
        while scene.status is Status.RUNNING:
            view = BlindView.observe(scene.view)
            x,ranks,commands,base,sites = encoder.encode(view)
            predicted = int(model(*tensors((x,ranks,commands,base))).argmax())
            oracle = teacher.commands(view.position,sites)
            actual = int(model(*tensors((x,ranks,oracle,base))).argmax())
            k = degree(view)
            activate = mode=="all" or (mode=="junction-only" and k>=3) or (mode=="corridor-only" and k<3)
            a = actual if activate else predicted
            if predicted!=actual:
                disagreements[k]+=1
                if view.last_move is not None and view.moved:
                    old_x,old_y=view.last_move.value
                    for label,action in (("public",predicted),("oracle",actual)):
                        if MOVES[action].value==(-old_x,-old_y):
                            reversals[f"{k}/{label}"]+=1
            moves.append(str(a))
            public_tape.append(str(predicted))
            oracle_tape.append(str(actual))
            degrees.append(str(k))
            scene.step(MOVES[a])
            if not scene.moved:
                raise ValueError("blocked physical move")
    encoder.encode.cache_clear()
    encoder.old.guard.inputs.cache_clear()
    return dict(name=row["name"],family=row["family"],mode=mode,moves="".join(moves),
                public="".join(public_tape),oracle="".join(oracle_tape),degree="".join(degrees),
                disagreements=disagreements,reverse_disagreements=reversals,steps=scene.steps,
                success=int(scene.status is Status.SUCCESS),status=scene.status.name,
                refuels=scene.refuels,repairs=scene.repairs)


def summarize(out,records):
    maps={}
    for r in records:
        group=maps.setdefault(r["name"],{})
        if r["mode"] in group:
            raise ValueError("duplicate ride")
        group[r["mode"]]=r
    assert all(set(g)==set(MODES) for g in maps.values())
    def scores(groups):
        return {m:sum(g[m]["success"] for g in groups) for m in MODES}
    pairs={}
    for mode in MODES[1:]:
        pairs[mode]=dict(gained=[n for n,g in maps.items() if g[mode]["success"]>g["none"]["success"]],
                         lost=[n for n,g in maps.items() if g[mode]["success"]<g["none"]["success"]])
    by_degree={}
    for m in MODES:
        counts,discord,reversed_action=Counter(),Counter(),Counter()
        for g in maps.values():
            r=g[m]
            counts.update(r["degree"])
            discord.update(r["disagreements"])
            reversed_action.update(r["reverse_disagreements"])
        by_degree[m]=dict(visits=counts,disagreements=discord,reverse_disagreements=reversed_action)
    result=dict(maps=len(maps),scores=scores(maps.values()),pairs=pairs,by_degree=by_degree,
                families={f:scores([g for g in maps.values() if g["none"]["family"]==f])
                          for f in sorted({r["family"] for r in records})},
                commands=sum(r["steps"] for r in records))
    result["interaction"]=result["scores"]["all"]+result["scores"]["none"]-sum(
        result["scores"][m] for m in ("junction-only","corridor-only"))
    write(out/"result.json",result)


def main(tag):
    pilot=tag=="AM-PHASE-p"
    if not pilot:
        assert json.loads((RUN/"AM-PHASE-p/result.json").read_bytes())["maps"]==10
    out=output(tag)
    try:
        anchor={}
        for part,pin in ANCHORS.items():
            path=RUN/f"AM-FACT-{part}/episodes.jsonl"
            if sha(path)!=pin:
                raise ValueError("original intervention changed")
            anchor.update({(r["name"],r["mode"]):r for r in read(path)})
        write(out/"parents.json",ANCHORS)
        bank=read(admitted(BANK))
        model=warm("SUM")
        assert float(model.base_mass)==0 and float(model.temperature)==1
        for ids in split()["held"]:
            for i in ids[:1] if pilot else ids[1:]:
                row=bank[i]
                for m in MODES:
                    r=ride(model,row,m)
                    append(out/"episodes.jsonl",r)
                    if m in ("none","all"):
                        ref=anchor[(row["name"],"PP" if m=="none" else "PO")]
                        assert all(r[k]==ref[k] for k in ("moves","steps","status","success","refuels","repairs"))
        records=read(out/"episodes.jsonl")
        if not pilot:
            records=read(RUN/"AM-PHASE-p/episodes.jsonl")+records
        summarize(out,records)
    except Exception as exc:
        write(out/"failure.json",dict(error=repr(exc)))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("AM-PHASE-p","AM-PHASE-t"))
    torch.set_num_threads(1)
    main(parser.parse_args().tag)
