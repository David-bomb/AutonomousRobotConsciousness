"""На собственных успешных поездках отделить поворот от продолжения прежнего движения."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from frontier_data import FOLDER
from iterated_native_data import BACK, NEW, OUT as BANK
from leader_frontier import ACTOR
from policy_impl import MOVES, Navigator, batch, encode
from protocol import HERE, course, digest, read
from trace_loops import OUT as TRACES

OUT=HERE/"turn-decisions"
TURNS=("turn-at-wall","turn-before-wall")


@torch.inference_mode()
def inspect(net,row,tape):
    env=course.CourseRide(row)
    states=[]
    kinds=[]
    for j,c in enumerate(tape["commands"],1):
        a=int(c)
        view=env.view()
        pos=view.position
        states.append(encode(view))
        done=env.step(a)[1]
        assert done==(j==tape["steps"])
        if env.view().position==pos:
            label="bump"
        elif view.last_move is None:
            label="start"
        elif not view.moved:
            label="after-bump"
        elif MOVES[a]==view.last_move:
            label="continue"
        else:
            dx,dy=view.last_move.value
            wall=view.window[1+dy][1+dx]=="#"
            label=TURNS[0] if wall else TURNS[1]
        kinds.append(label)
    assert env.record()==tape
    probs=[]
    for j in range(0,len(states),32):
        q=net(*batch(states[j:j+32],"cpu"))
        probs.extend((q/.25).softmax(1).tolist())
    return dict(commands=tape["commands"],kinds=kinds,greedy=[int(np.argmax(p)) for p in probs],
                prob=[p[int(a)] for p,a in zip(probs,tape["commands"],strict=True)],return_=tape["actual_return"])


def main():
    torch.set_num_threads(1)
    maps=read(BANK/"banks.json")
    ids=maps["old"]+maps["added"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    new=read(NEW/"complete.json")["additional_native"]
    weights=ACTOR/"weights.pt"
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),bank=digest(BANK/"banks.json"),
        data=digest(BANK/"data.json"),donor=digest(weights),old=digest(TRACES/"result.json"),additional=digest(NEW/"complete.json"),
        design="On all 655 original successful physical train tapes, classify each source action from its actual state as start, bump, recovery after prior bump, continued previous successful heading, turn with visible wall ahead in the previous heading, or other moved turn. Record the online28 donor's one-view probability and greedy agreement before executing that archived action. A turn is descriptive; alternative successful paths can disagree with the tape.",
        rule="If >=2000 moved turns across at least four families and their greedy agreement is >=10 percentage points below straight continuations, compare uniform timestamps with matched oversampling of certified turns; both see the same parents, orientations, terminal rewards and update budgets."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    history=defaultdict(Counter)
    families=defaultdict(lambda:defaultdict(Counter))
    for tid in ids:
        if (HERE/"verified-target.json").exists(): return
        src=new[tid]["native"] if tid in new else read(TRACES/"cases"/(tid+".json"))["raw"]
        row=tasks[tid]
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            course.register(path,inspect(net,row,src))
        case=read(path)
        assert case["commands"]==src["commands"] and case["return_"]==src["actual_return"]
        for label in set(case["kinds"]):
            js=[i for i,k in enumerate(case["kinds"]) if k==label]
            agree=sum(case["greedy"][i]==int(src["commands"][i]) for i in js)
            prob=sum(case["prob"][i] for i in js)
            for tally in (history[label],families[row["family"]][label]):
                tally.update(maps=1,actions=len(js),agreements=agree,prob_sum=prob)
    n=sum(history[k]["actions"] for k in TURNS)
    turns=sum(history[k]["agreements"] for k in TURNS)/n
    straight=history["continue"]["agreements"]/history["continue"]["actions"]
    nf=sum(any(c[k]["actions"]>0 for k in TURNS) for c in families.values())
    gate=n>=2000 and nf>=4 and straight-turns>=.10
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),maps=len(ids),counts=history,
                    families=families,turns=n,turn_agreement=turns,straight_agreement=straight,eligible=gate))
    print("Native archived turns",len(ids),dict(history),turns,straight,gate,flush=True)


if __name__=="__main__":
    main()
