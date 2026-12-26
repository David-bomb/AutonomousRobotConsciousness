"""Подхват архивного успешного маршрута с исходной целью, памятью и физикой поездки."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch

from frontier_data import FOLDER
from native_success_inventory import OUT as ARCHIVE
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read

OUT = HERE/"native-suffix"
PARENT = HERE/"runs/grpo-g4-grpo-s95002-retry-16-groups/131072"
BANDS = (2,8,16,32,0)


@torch.inference_mode()
def trials(net, row, prefix, seed):
    envs = [course.CourseRide(row) for _ in range(5)]
    for env in envs:
        for move in prefix:
            assert not env.step(int(move))[1]
    assert all(env.view()==envs[0].view() for env in envs)
    rngs = [random.Random(f"{seed}/{i}") for i in range(len(envs))]
    cache = {}
    active = list(range(len(envs)))
    while active:
        views = [envs[i].view() for i in active]
        fresh = list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            q = net(*batch([encode(v) for v in fresh],"cpu"))
            argmax = q.argmax(1).tolist()
            cdfs = (q/.25).softmax(1).double().cumsum(1).tolist()
            cache.update(zip(fresh,zip(argmax,cdfs,strict=True),strict=True))
        remain = []
        for i,v in zip(active,views,strict=True):
            a, cdf = cache[v]
            if i:
                u = rngs[i].random()
                a = next((k for k,p in enumerate(cdf[:-1]) if u<p),7)
            if not envs[i].step(a)[1]:
                remain.append(i)
        active = remain
    records = [env.record() for env in envs]
    assert all(r["commands"].startswith(prefix) and len(r["commands"])==r["steps"]>len(prefix) for r in records)
    return records


def main():
    torch.set_num_threads(1)
    tasks = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    inventory = ARCHIVE/"success-inventory.json"
    best = read(inventory)["best"]
    by_family = defaultdict(list)
    for tid, ride in best.items():
        if ride["steps"]>32:
            by_family[tasks[tid]["family"]].append(tid)
    ids = []
    for family, options in sorted(by_family.items()):
        ids.extend(random.Random("E103-native-suffix/"+family).sample(sorted(options),8))
    assert len(set(ids))==80
    weights = PARENT/"weights.pt"
    assert read(PARENT/"dev-native-cpu-replay.json")["weights"]==digest(weights)
    course.register(OUT/"probe-registration.json",dict(train=digest(FOLDER/"train.json"), inventory=digest(inventory),
        weights=digest(weights), cases=ids, seed=103240, temperature=.25, count=5, bands=BANDS, script=digest(Path(__file__)),
        design="Select eight training maps per family with an archived successful native route longer than 32 commands. Replay an observed prefix of that route with no changes to A, B, map, stocks, memory or time. Greedy and four sampled continuations with independent seeds; common random numbers between prefix lengths on the same map. Band 0 uses no prefix. This subset conditions on historical success.",
        decision="Consider paired CUDA reverse-prefix training only when an intermediate suffix produces at least 8 groups with both a real finish and a real loss, and more greedy finishes than from the original start."))
    net = Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    sums = {}
    for band in BANDS:
        metrics = Counter()
        for tid in ids:
            prefix = best[tid]["commands"][:-band] if band else ""
            file = OUT/"probe"/str(band)/(tid+".json")
            if not file.exists():
                records = trials(net,tasks[tid],prefix,"103240/"+tid)
                course.register(file,dict(task=tid,band=band,prefix=prefix,records=records))
            receipt = read(file)
            records = receipt["records"]
            assert receipt["prefix"]==prefix and receipt["task"]==tid and len(records)==5 and all(r["commands"].startswith(prefix) for r in records)
            n = sum(r["success"] for r in records[1:])
            metrics.update(maps=1,greedy=records[0]["success"],sampled=n,mixed=int(0<n<4),all_failed=int(n==0),
                           physical_commands=sum(r["steps"] for r in records),prefilled_commands=5*len(prefix))
        sums[str(band)] = metrics
        print("suffix probe",band,dict(metrics),flush=True)
    eligible = [b for b in (8,16,32) if sums[str(b)]["mixed"]>=8 and sums[str(b)]["greedy"]>sums["0"]["greedy"]]
    course.register(OUT/"probe-result.json",dict(registration=digest(OUT/"probe-registration.json"), counts=sums, eligible=eligible))


if __name__=="__main__":
    main()
