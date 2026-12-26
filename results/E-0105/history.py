"""Locate the first sampling difference in historical, otherwise paired trajectories."""
from cuda_profile import HERE, ORIGINAL, PAIRED, prepare


def ordered(rows):
    return sorted(rows,key=lambda r:(r["grpo_group"],r["grpo_member"]))


def boundaries(tape, names):
    start = steps = updates = 0
    seen = set()
    ends = []
    while start < len(tape):
        target = min(1024,8192-steps) if steps < 8192 else 1024
        size = 0
        while size < target and start < len(tape):
            pack = tape[start:start+32]
            assert len(pack) == 32
            assert len({r["grpo_group"] for r in pack}) == 8
            size += sum(r["steps"] for r in pack)
            seen.update(r["name"] for r in pack)
            start += 32
        updates += 2*((size+47)//48)
        steps += size
        ends.append(dict(episodes=start,commands=steps,updates=updates,full=names<=seen and steps>=8192,
                         reached_target=size>=target))
    return ends


def first_choice(x, y, tasks):
    from course import CourseRide
    offset = 0
    for i in range(0,min(len(x),len(y)),32):
        a,b = ordered(x[i:i+32]),ordered(y[i:i+32])
        for r,s in zip(a,b,strict=True):
            assert (r["name"],r["grpo_group"],r["grpo_member"]) == (s["name"],s["grpo_group"],s["grpo_member"])
        for t in range(max(r["steps"] for r in a)):
            for idx,(r,s) in enumerate(zip(a,b)):
                if r["steps"] <= t:
                    continue
                offset += 1
                if r["commands"][t] != s["commands"][t]:
                    ride = CourseRide(tasks[r["name"]])
                    for c in r["commands"][:t]:
                        ride.step(int(c))
                    obs = ride.view()
                    return dict(command=offset,episode_line=x.index(r)+1,pack=i//32+1,step=t+1,
                                group=r["grpo_group"],member=r["grpo_member"],map=r["name"],
                                position=obs.position,window=obs.window,
                                action=[r["commands"][t],s["commands"][t]],
                                finish=[r["success"],s["success"]],
                                returns=[r["actual_return"],s["actual_return"]])
    raise ValueError("No difference")


def audit():
    torch = prepare()
    from paired_curriculum import course, CFG, curriculum
    from common import read, digest, lines
    from alternatives import PolicyLearner
    from block_restore import load_state, initial_weights, replay_record
    blocks, archived = curriculum()
    assert archived == read(PAIRED/"registration.json")["plans"] == read(ORIGINAL/"registration.json")["archived_blocks"]
    same_initial = {digest(p/"initial.pt") for p in (ORIGINAL/"scratch",PAIRED,HERE/"A/scratch",HERE/"B/scratch")}
    assert len(same_initial)==1
    assert digest(ORIGINAL/"scratch/before/rides.json") == digest(PAIRED/"before/rides.json")
    evidence = dict(source=digest(HERE/"history.py"),initial=same_initial.pop(),pools=len(archived),blocks=[])
    for i,(_,seed,pools) in enumerate(blocks,1):
        left = ORIGINAL/"scratch"/f"b{i:02}"
        right = PAIRED/("common" if i<=6 else "frozen")/f"b{i:02}"
        assert seed == read(left/"plan.json")["seed"] == read(right/"plan.json")["seed"]
        state = load_state(left/"state.pt.gz")
        deck = state["deck"]
        other = read(right/"maps.json")
        key = lambda r:(r["name"],tuple(r["grid"]),r["fuel"],r["health"])
        for first,second,third in zip((deck.current,deck.prior,deck.variants),pools,
                [other[k] for k in ("current","review","extra")],strict=True):
            assert list(map(key,first))==list(map(key,second))==list(map(key,third))
        x,y = (lines(f/"train.jsonl") for f in (left,right))
        assert len(x)==len(y)
        names = {r["name"] for r in pools[0]}
        comparisons = {}
        for label,tape,stats in [("E102",x,read(left/"train-result.json")),("E104",y,read(right/"summary.json"))]:
            ends = boundaries(tape,names)
            assert ends[-1]["commands"]==stats["commands"] and ends[-1]["updates"]==stats["updates"]
            stop = next((e["episodes"] for e in ends if e["full"] and e["reached_target"]),None)
            comparisons[label] = dict(waves=len(ends),coverage_stop=stop,**ends[-1])
        evidence["blocks"].append(dict(block=i,seed=seed,**comparisons))
        if i==1:
            tasks = {r["name"]:r for r in pools[0]}
            assert x[:160]==y[:160]
            assert boundaries(x[:160],names)==boundaries(y[:160],names)
            for rec in x[:160]:
                got = replay_record(course.CourseRide(tasks[rec["name"]]),rec["commands"])
                assert all(got[k]==rec[k] for k in ("success","steps","actual_return","shortest","status","commands"))
            evidence["shared_waves"] = boundaries(x[:160],names)
            evidence["divergence"] = first_choice(x,y,tasks)
            a,b = ordered(x[160:192]),ordered(y[160:192])
            evidence["sixth"] = dict(different_commands=sum(r["commands"]!=s["commands"] for r,s in zip(a,b)),
                same_returns=all(r["actual_return"]==s["actual_return"] for r,s in zip(a,b)))
        packs = [j//32+1 for j in range(0,len(x),32)
                 if [r["name"] for r in ordered(x[j:j+32])] != [r["name"] for r in ordered(y[j:j+32])]]
        evidence["blocks"][-1]["first_different_pack_of_maps"] = min(packs, default=None)
    dev = course.assess_rows("dev")
    evidence["dev"] = {}
    for kind,root in (("E102",ORIGINAL/"scratch"),("E104",PAIRED/"frozen")):
        weights = root/"b12/weights.pt"
        plan = read(root/"dev/plan.json")
        assert plan["weights"]==digest(weights) and plan["ids"]==[r["name"] for r in dev]
        records = {r["name"]:r for r in read(root/"dev/rides.json")}
        net = PolicyLearner(CFG).net
        net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
        net.eval()
        count = 0
        with torch.no_grad():
            for j in range(0,100,32):
                active = [course.CourseRide(course.enriched(r)) for r in dev[j:j+32]]
                cache = {}
                while active:
                    views = [r.view() for r in active]
                    fresh = list(dict.fromkeys(v for v in views if v not in cache))
                    if fresh:
                        cache.update(zip(fresh,net(*course.trainer.tensors(
                            [course.trainer.encode(v) for v in fresh])).argmax(1).tolist()))
                    new = []
                    for view,ride in zip(views,active):
                        r = records[ride.row["name"]]
                        cmd = int(r["commands"][ride.env.steps])
                        count += 1
                        assert cmd==cache[view]
                        if ride.step(cmd)[1]:
                            assert ride.record()==r
                        else:
                            new.append(ride)
                    active = new
        wins = sum(r["success"] for r in records.values())
        assert wins == read(root/"dev/result.json")["successes"]
        evidence["dev"][kind] = dict(actions=count,wins=wins,tensors=initial_weights(net.state_dict()),
                                     weights=digest(weights),tape=digest(root/"dev/rides.json"))
    course.register(HERE/"historical.json",evidence)
    print(evidence["divergence"],evidence["dev"])


if __name__=="__main__":
    audit()
