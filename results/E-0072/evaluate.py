from collections import Counter
from common import *


def evaluate(m,out,tag,baseline=False):
    refs={r["name"]:r for r in read(admitted(REF))}
    result=Counter();families=Counter();stops=Counter();gained=[];lost=[]
    for r in read(admitted(DEV)):
        e=environment(r);actor=Policy(m);moves=[];disagreements=0
        while e.status is Status.RUNNING:
            v=BlindView.observe(e.view);move=actor(v);a=MOVES.index(move)
            disagreements+=int(actor.features(v)[a,63]);moves.append(a);e.step(move)
        actual=dict(name=r["name"],family=r["family"],choices=disagreements,**record(e,moves))
        ref=refs[r["name"]]
        if baseline:
            for key in ("moves","steps","status","refuels","repairs","success"):
                if actual[key]!=ref[key]:raise ValueError((r["name"],key))
        append(out/(tag+".jsonl"),actual)
        result["score"]+=actual["success"];result["steps"]+=actual["steps"];result["choices"]+=disagreements
        result["success_steps"]+=actual["success"]*actual["steps"]
        families[r["family"]]+=actual["success"];stops[actual["status"]]+=1
        if actual["success"]>ref["success"]:gained.append(r["name"])
        if actual["success"]<ref["success"]:lost.append(r["name"])
        actor.features.cache_clear();actor.future.calculate.cache_clear()
    score=dict(tag=tag,**result,families=families,stops=stops,gained=gained,lost=lost)
    append(out/"scores.jsonl",score)
    return score


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("A00","A02"))
    p.add_argument("--arm",choices=("A","S"));args=p.parse_args()
    if (args.tag=="A02")!=(args.arm is not None):p.error("A02 requires one arm")
    out=output(args.tag+("-"+args.arm if args.arm else ""));torch.set_num_threads(1);m=initial()
    if args.tag=="A00":evaluate(m,out,"zero",True)
    else:
        n=json.loads((RUN/"A01-budget/result.json").read_text())["updates"];best=None
        for u in (n//4,n//2,n):
            file=RUN/f"A01t-{args.arm}"/f"rl-{u:03}.pt"
            m.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
            s=evaluate(m,out,f"rl-{u:03}");rank=(s["score"],-s["success_steps"],-u)
            if best is None or rank>best:
                best=rank;(out/"frozen.pt").write_bytes(file.read_bytes())
                write(out/"selection.json",dict(update=u,score=s["score"],sha=sha(file)))
