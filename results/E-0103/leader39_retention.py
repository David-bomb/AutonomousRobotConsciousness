"""Повторить успешную подготовку из новых весов и отделить обновление мягких целей."""
from pathlib import Path
import shutil
from unittest.mock import patch
import numpy as np
import torch
import elite_budget_checkpoint as trainer
import paired_policy_student as paired
import side_passage_student as base
from early_family39 import LEADER,PARENT as PREP38
from frontier_data import FOLDER
from orientation37_transfer import PARENT as PREP37
from own_grpo_transfer import transfer
from protocol import HERE,SEED,course,digest,read
from second_policy_decisions import save
from train_policy_drift import network

OUT=HERE/"leader39-retention"
STEPS=base.STEPS
ONLINE=(1024,4096,16384,65536,131072)


def register():
    proof=read(base.OUT/"online-39.json")
    previous=base.OUT/"prior/models/warm/state.pt"
    assert proof["source"]==digest(PREP38/"weights.pt") and proof["weights"]==digest(LEADER/"weights.pt")
    spec=dict(code=digest(Path(__file__)),teacher37=digest(PREP37/"weights.pt"),source38=proof["source"],source39=proof["weights"],
              state38=digest(previous),old=digest(base.OUT/"registration.json"),bank=digest(base.OUT/"data.json"),
              trainer=digest(Path(trainer.__file__)),device="cuda",seed=SEED,prep=STEPS,online=ONLINE,
              design="Reproduce the sequence 37 to 38 by return-weighted native actions plus old policy soft targets, "
              "then actual GRPO to 39. First extend the exact former 38 preparatory model, Adam, RNG and step2048 "
              "through 4096 and 8192 on identical targets and draws; preserve its original source files. Nominate a "
              "continued checkpoint for online only if it matches dev38 or gains on held13 with dev>=30. In a separate "
              "matched pair re-initialize from authenticated online39, fresh prep Adam .0001: one arm uses the fixed "
              "37 probabilities, the other re-evaluates the 39 teacher on EXACTLY the same established anchor and "
              "decision inputs. All native winning actions, other targets, observations, weights, RNG, quotas of "
              "48+24+24 and physical orientations match. Choose each by held40/d32/d16/early, plus best by dev/stage/early. "
              "Transfer all distinct nominees and the unprepared source39 directly to equal-budget native G4 x16 GRPO "
              "with fresh Adam .000025. Repeat the best prepared continuation and direct reference on seed+1 if it "
              "beats both 39 and same-budget direct. At most one further generation, only if that advantage is also "
              "present on seed+1 and the first-seed peak is >39; in that generation the stale teacher is 39 and the "
              "fresh teacher is the verified first-seed winner. All updates remain CUDA; training-only soft targets "
              "are computed on CPU from public inputs. Retain the single original view for every physical evaluation.")
    course.register(OUT/"registration.json",spec)
    return spec


def active_indices(data,opts):
    source,offset,_=opts
    _,_,prefix,strata=source
    anchors=sorted({prefix+t for family in strata["anchor"] for parent in family for t in parent})
    indices=np.r_[anchors,np.arange(offset,len(data["action"]))]
    assert len(indices)==len(set(data["action"][indices].tolist())) and min(data["action"][indices])>=8
    return indices,len(anchors)


@torch.inference_mode()
def project(root,indices,data):
    net=network(root/"weights.pt")
    result=[]
    for i in range(0,len(indices),32):
        x=indices[i:i+32]
        inputs=[torch.from_numpy(data[k][x]).to(dtype=d) for k,d in (("grids",torch.uint8),("geometry",torch.long),("local",torch.float32))]
        result.append((net(*inputs)/.25).softmax(1).numpy())
    return np.concatenate(result)


def targets(g,source,former,data,tables,opts):
    torch.set_num_threads(1)
    dest=OUT/f"generation{g}"
    ids,anchors=active_indices(data,opts)
    pos=data["action"][ids]
    original=tables["prior"][pos].numpy()
    path=dest/"soft-targets.npz"
    f=dest/"target-check.json"
    if not f.exists():
        old=project(former,ids,data)
        if g==1:
            assert np.allclose(old,original,atol=2e-6,rtol=2e-5)
            old=original.copy()
        else:
            with np.load(OUT/"generation1"/"soft-targets.npz",allow_pickle=False) as previous:
                assert np.array_equal(previous["pos"],pos) and np.allclose(previous["fresh"],old,atol=2e-6,rtol=2e-5)
                old=previous["fresh"].copy()
        new=project(source,ids,data)
        assert np.allclose(new.sum(1),1.,atol=2e-6) and np.allclose(old.sum(1),1.,atol=2e-6)
        save(path,dict(pos=pos,old=old,fresh=new))
        p,q=old.astype(np.float64),new.astype(np.float64)
        kl=(p*(np.log(np.maximum(p,1e-30))-np.log(np.maximum(q,1e-30)))).sum(1)
        regions={}
        for label,sl in (("anchor",slice(0,anchors)),("decisions",slice(anchors,None))):
            regions[label]=dict(n=len(p[sl]),changed_argmax=int(np.sum(p[sl].argmax(1)!=q[sl].argmax(1))),mean_KL=float(kl[sl].mean()))
        course.register(f,dict(source=digest(source/"weights.pt"),previous=digest(former/"weights.pt"),data=digest(base.OUT/"data.json"),
                        table=digest(path),regions=regions,ordinary_48_actions_unchanged=True))
    r=read(f)
    assert r["source"]==digest(source/"weights.pt") and r["previous"]==digest(former/"weights.pt") and r["table"]==digest(path)
    with np.load(path,allow_pickle=False) as keep:
        assert np.array_equal(keep["pos"],pos)
        out={}
        for label in ("old","fresh"):
            table=tables["prior"].clone()
            table[pos]=torch.from_numpy(keep[label])
            out[label]=table
    return out


def check():
    spec=register()
    data,tables,opts,_=base.load()
    both=targets(1,LEADER,PREP37,data,tables,opts)
    assert torch.equal(tables["prior"],both["old"])
    rng=np.random.default_rng(SEED)
    for _ in range(500):
        idx=base.draw(rng,opts,None)
        actions=data["action"][idx]
        assert torch.equal(both["old"][actions[:48]],both["fresh"][actions[:48]])
        assert torch.allclose(both["fresh"][actions].sum(1),torch.ones(96),atol=2e-6)
    ck=torch.load(base.OUT/"prior/models/warm/state.pt",map_location="cpu",weights_only=False)
    net=torch.load(PREP38/"weights.pt",map_location="cpu",weights_only=True)["state"]
    assert ck["step"]==2048 and ck["registration"]==digest(base.OUT/"prior/registration.json") and ck["adam"]["state"]
    assert all(torch.equal(v,ck["net"][k]) for k,v in net.items())
    course.register(OUT/"check.json",dict(code=spec["code"],same_37_target_table=True,matched_batches=500,
                    continued_step=ck["step"],identical_state38=True,refresh=digest(OUT/"generation1/target-check.json")))
    print("New source39 teacher projections",read(OUT/"generation1/target-check.json")["regions"],flush=True)


def fit(dest,source,b,table,data,opts,held):
    def loss(q,idx,weight):
        return paired.cross_entropy(q,table[idx],weight)
    with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",source),patch.object(trainer,"draw",base.draw),patch.object(trainer,"objective",loss):
        r=trainer.train("warm",b,data,opts,None,held)
    return dict(step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],**{k:r["probe"][k]["wins"] for k in ("native","d32","d16")})


def continue38(data,tables,opts,held):
    dest=OUT/"continued38"
    ref=base.OUT/"prior"
    state=dest/"models/warm/state.pt"
    course.register(dest/"registration.json",read(ref/"registration.json"))
    assert digest(dest/"registration.json")==digest(ref/"registration.json")
    if not state.is_file():
        state.parent.mkdir(parents=True,exist_ok=True)
        temp=state.with_suffix(".copy")
        shutil.copyfile(ref/"models/warm/state.pt",temp)
        assert digest(temp)==digest(ref/"models/warm/state.pt")
        temp.replace(state)
    table=tables["prior"].cuda()
    points=[fit(dest,PREP37,b,table,data,opts,held) for b in (4096,8192)]
    allowed=[p for p in points if p["dev"]>=38 or p["native"]>13 and p["dev"]>=30]
    nominee=max(allowed,key=lambda p:(p["dev"],p["native"],p["d32"],-p["step"])) if allowed else None
    course.register(dest/"nomination.json",dict(points=points,nominee=nominee,original=digest(PREP38/"summary.json")))
    if nominee:
        rs=transfer("prior38-continued-"+str(nominee["step"]),dest/"models/warm"/str(nominee["step"]),ONLINE)
    else:
        rs=[]
    if not (HERE/"verified-target.json").exists():
        course.register(dest/"complete.json",dict(outcomes=rs))


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    spec=register()
    assert read(OUT/"check.json")["code"]==spec["code"] and torch.cuda.is_available()
    data,tables,opts,_=base.load()
    held=read(FOLDER/"probe.json")
    if not (OUT/"continued38/complete.json").exists():
        continue38(data,tables,opts,held)
    if (HERE/"verified-target.json").exists():
        return
    source,former=LEADER,PREP37
    completed=[]
    for g in (1,2):
        root=OUT/f"generation{g}"
        ys=targets(g,source,former,data,tables,opts)
        points=[]
        for b in STEPS:
            for arm in ("old","fresh"):
                dest=root/arm
                course.register(dest/"registration.json",dict(common=digest(OUT/"registration.json"),arm=arm,
                                projection=digest(root/"target-check.json"),source=digest(source/"weights.pt")))
                p=fit(dest,source,b,ys[arm].cuda(),data,opts,held)
                points.append(dict(arm=arm,**p))
        nominees={"held-"+arm:max((p for p in points if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for arm in ys}
        nominees["dev"]=max(points,key=lambda p:(p["dev"],p["stage"],-p["step"]))
        course.register(root/"nominations.json",dict(points=points,choices=nominees))
        def direct(seed,budgets):
            return transfer(f"retention39-g{g}-direct",source,budgets,seed)
        def trained(p,seed,budgets):
            return transfer(f"retention39-g{g}-{p['arm']}-{p['step']}",root/p["arm"]/"models/warm"/str(p["step"]),budgets,seed)
        controls=direct(SEED,ONLINE)
        if (HERE/"verified-target.json").exists():
            return
        unique={}
        outcomes={}
        for tag,p in nominees.items():
            if p["weights"] not in unique:
                unique[p["weights"]]=trained(p,SEED,ONLINE)
            if (HERE/"verified-target.json").exists():
                return
            outcomes[tag]=unique[p["weights"]]
        tag,best=max(((k,v) for k,rs in outcomes.items() for v in rs),key=lambda t:(t[1]["dev"],t[1]["stage"],-t[1]["budget"]))
        b=best["budget"]
        repeat=None
        advance=False
        if best["dev"]>max(39,next(p["dev"] for p in controls if p["budget"]==b)):
            limits=[x for x in ONLINE if x<=b]
            alt=trained(nominees[tag],SEED+1,limits)
            if (HERE/"verified-target.json").exists():
                return
            ctrl=direct(SEED+1,limits)
            if (HERE/"verified-target.json").exists():
                return
            repeat=dict(alt=alt,control=ctrl)
            advance=alt[-1]["dev"]>ctrl[-1]["dev"]
        d=dict(source=digest(source/"weights.pt"),controls=controls,outcomes=outcomes,repeat=repeat,advance=advance)
        course.register(root/"complete.json",d)
        completed.append(d)
        if not advance or g==2:
            break
        p=nominees[tag]
        next_source=HERE/"runs"/f"grpo-g4-retention39-g{g}-{p['arm']}-{p['step']}-s{SEED}-elite-transfer"/str(b)
        from replay_leader import replay
        assert replay(next_source)["dev"]==best["dev"] and digest(next_source/"weights.pt")==best["weights"]
        former,source=source,next_source
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),cycles=completed,
                    continued38=read(OUT/"continued38/complete.json")))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]:
        check()
    else:
        main()
