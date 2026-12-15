"""Выбрать второго исследователя по учебным поездкам с одной заменой команды между RL-политиками."""
from collections import Counter
from pathlib import Path

import torch

from frontier_data import FOLDER
from native_suffix_probe import PARENT
from policy_impl import Navigator, batch, encode
from protocol import DONORS, HERE, course, digest, read

OUT=HERE/"teacher-fork"
ACTOR=HERE/"runs/grpo-g4-elite-warm-s95002-elite-transfer/65536"
TEACHERS={"cold-grpo":HERE/"runs/grpo-g4-elite-cold-s95002-elite-transfer/65536/weights.pt",
          "previous-grpo":PARENT/"weights.pt","llds":HERE/"runs/llds-g32-grpo-s95002/65536/weights.pt","sarsa":DONORS["sarsa"]}


@torch.inference_mode()
def choose_many(net,views,cache):
    fresh=list(dict.fromkeys(v for v in views if v not in cache))
    for pos in range(0,len(fresh),32):
        vs=fresh[pos:pos+32]
        q=net(*batch([encode(v) for v in vs],"cpu"))
        cache.update(zip(vs,q.argmax(1).tolist(),strict=True))


def drive(net,env,cache):
    views=[]
    while True:
        v=env.view()
        views.append(v)
        choose_many(net,[v],cache)
        if env.step(cache[v])[1]:
            return views,env.record()


def paired(actor,teachers,row):
    cache={}
    views,base=drive(actor,course.CourseRide(row),cache)
    answers={}
    for name,teacher in teachers.items():
        alt={}
        choose_many(teacher,views,alt)
        t=next((i for i,v in enumerate(views) if cache[v]!=alt[v]),None)
        if t is None:
            answers[name]=dict(step=None,record=base)
            continue
        env=course.CourseRide(row)
        prefix=base["commands"][:t]
        for move in prefix:
            assert not env.step(int(move))[1]
        assert env.view()==views[t]
        v=views[t]
        if env.step(alt[v])[1]:
            record=env.record()
        else:
            _,record=drive(actor,env,cache)
        assert record["commands"].startswith(prefix+str(alt[v])) and cache[v]!=alt[v]
        answers[name]=dict(step=t,old=cache[v],alternative=alt[v],record=record)
    return dict(base=base,teachers=answers)


def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    split=read(HERE/"module-merge/registration.json")["split"]
    assert len(set(split["fit"]+split["selection"]))==240
    actor_weights=ACTOR/"weights.pt"
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"]==digest(actor_weights)
    spec=dict(actor=digest(actor_weights),candidates={k:digest(f) for k,f in TEACHERS.items()},code=digest(Path(__file__)),
        maps=digest(FOLDER/"train.json"),split=split,
        design="One verified greedy online 28 actor from native A. Substitute just the first action where another independently learned policy's greedy choice differs on the same BlindView. Actor drives all remaining steps. Four potential donor policies on 120 released training maps.",
        rule="Select donor by descending net new finishes, then new wins, then lower total physical commands of modified rides, then donor name. On other 120 training maps confirm only the chosen donor. Consider a separate importance-corrected online GRPO exploration experiment only when confirmation gains at least three net wins and at least four individual rescues.")
    course.register(OUT/"registration.json",spec)
    def network(weights):
        net=Navigator().eval()
        net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
        return net
    actor=network(actor_weights)
    all_teachers={k:network(w) for k,w in TEACHERS.items()}
    nominated=None
    for stage in ("fit","selection"):
        teachers=all_teachers if nominated is None else {nominated:all_teachers[nominated]}
        counts={k:Counter() for k in teachers}
        for tid in split[stage]:
            if (HERE/"verified-target.json").exists():
                return
            file=OUT/stage/(tid+".json")
            if not file.exists():
                course.register(file,paired(actor,teachers,tasks[tid]))
            pair=read(file)
            assert set(pair["teachers"])==set(teachers) and pair["base"]["name"]==tasks[tid]["name"]
            for name,entry in pair["teachers"].items():
                baseline,alt=pair["base"],entry["record"]
                a,b=bool(baseline["success"]),bool(alt["success"])
                counts[name].update(maps=1,changed=int(entry["step"] is not None),baseline=int(a),intervened=int(b),
                             rescued=int(b and not a),lost=int(a and not b),net=int(b)-int(a),
                             base_commands=baseline["steps"],altered_commands=alt["steps"])
        if stage=="fit":
            nominated=min(counts,key=lambda k:(-counts[k]["net"],-counts[k]["rescued"],counts[k]["altered_commands"],k))
            course.register(OUT/"nomination.json",dict(stats=counts,selected=nominated,registration=digest(OUT/"registration.json")))
            print("Teacher fit",nominated,{k:(c["rescued"],c["lost"]) for k,c in counts.items()},flush=True)
        else:
            c=counts[nominated]
            gate=c["net"]>=3 and c["rescued"]>=4
            course.register(OUT/"probe-result.json",dict(nomination=digest(OUT/"nomination.json"),stats=c,eligible=gate))
            print("Teacher confirmation",nominated,dict(c),gate,flush=True)


if __name__=="__main__":
    main()
