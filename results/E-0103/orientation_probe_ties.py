"""После подготовки измерить устойчивость жадного хода на одних и тех же состояниях."""
from pathlib import Path
import sys
import torch

from protocol import HERE,course,digest,read
from early_family39 import PARENT
from frontier_data import FOLDER
from orientation_ties import ARMS,STEPS,OUT as SOURCE,MAPS
from rotation_probe import transformed
from policy_impl import batch,encode,Navigator

OUT=HERE/"orientation-probe-ties"
REFERENCE=PARENT/"frontier-probe/native/rides.json"


def prepare():
    rows=read(FOLDER/"probe.json")["native"]
    assert len(rows)==len(read(REFERENCE))==40
    ref={p["name"]:p for p in read(REFERENCE)}
    cert=read(PARENT/"frontier-probe.json")
    assert cert["weights"]==digest(PARENT/"weights.pt") and cert["probe"]==digest(FOLDER/"probe.json")
    assert cert["scores"]["native"]["wins"]==sum(p["success"]for p in ref.values())==13
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),probe=cert["probe"],
        original=digest(REFERENCE),reference=cert["weights"],comparison=digest(SOURCE/"registration.json"),
        design="Fixed pre-action inputs at floor(j * T / 8) for j from 0 to 7, unique per trajectory. "
        "Replay all reference commands on all eight grids. Compare aligned action logits and greedy actions "
        "to the native orientation. Count rotations and reflections separately, grouped by pooling alignment. "
        "Diagnostic only. Neither conclusions about task success nor any optimizer/model selection."))
    parts=[]
    commands=0
    for row in rows:
        rec=ref[row["name"]]
        length=rec["steps"]
        assert length==len(rec["commands"])>0
        indices=sorted({j*length//8 for j in range(8)})
        regular=rec["w"]%4==0 and rec["h"]%4==0
        envs=[course.CourseRide(row)]+[course.CourseRide(transformed(row,g%4,g>=4))for g in range(1,8)]
        for t,cmd in enumerate(rec["commands"]):
            if t in indices:parts.append((row["name"],t,regular,[encode(e.view())for e in envs]))
            for g,e in enumerate(envs):assert e.step(int(MAPS[g,int(cmd)]))[1]==(t==length-1)
            commands+=8
        assert envs[0].record()==rec
        for e in envs[1:]:
            r=e.record()
            for k in ("success","status","shortest","steps","bumps","actual_return","services"):
                assert r[k]==rec[k]
    course.register(OUT/"panels.json",dict(commands=commands,reference_trips=40,transformed_trips=280,
        inputs=[(name,t,reg)for name,t,reg,_ in parts]))
    return parts


@torch.inference_mode()
def measure(folder,dest,parts):
    ck=folder/"weights.pt"
    meta=read(folder/"summary.json")
    assert meta["weights"]==digest(ck)
    if dest.exists():
        assert read(dest)["weights"]==digest(ck)
        return
    net=Navigator().eval()
    net.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True)["state"])
    flat=[z for _,_,_,group in parts for z in group]
    values=torch.cat([net(*batch(flat[i:i+32],"cpu")) for i in range(0,len(flat),32)]).reshape(-1,8,8)
    aligned=values.gather(2,torch.as_tensor(MAPS)[None].expand(len(parts),-1,-1))
    # Сохраняем исходный выбор при ничьей до перестановки выходов.
    a=values.argmax(2)
    moves=torch.as_tensor(MAPS).argsort(1)[None].expand(len(parts),-1,-1).gather(2,a[:,:,None]).squeeze(2)
    regular=torch.tensor([k for _,_,k,_ in parts])
    report={}
    for group,ids in (("regular",regular),("other",~regular)):
        stats={}
        for label,s in (("rotations",slice(1,4)),("reflections",slice(4,8))):
            gap=(aligned[ids,s]-aligned[ids,:1]).abs()
            eq=moves[ids,s]==moves[ids,:1]
            stats[label]=dict(matches=int(eq.sum()),n=eq.numel(),max_error=gap.amax().item(),mean_error=gap.mean().item())
        report[group]=stats
    course.register(dest,dict(registration=digest(OUT/"registration.json"),panel=digest(OUT/"panels.json"),
        weights=digest(ck),scores=report,actions=moves.tolist()))
    print(dest.stem,[(k,key,v["matches"],v["n"],round(v["max_error"],5))for k,val in report.items()for key,v in val.items()],flush=True)


def main():
    torch.set_num_threads(1)
    parts=prepare()
    for b in STEPS:
        for a in ARMS:
            p=SOURCE/a/str(b)
            if (HERE/"verified-target.json").exists():return
            if (p/"summary.json").exists():
                measure(p,OUT/f"{a}-{b}.json",parts)
    if (SOURCE/"complete.json").exists():
        for p in read(SOURCE/"complete.json")["outcomes"]:
            measure(HERE/p["folder"],OUT/("online-%s-%d-%d.json"%(p["arm"],p["seed"],p["budget"])),parts)


if __name__=="__main__":main()
