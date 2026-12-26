"""Causal check with real on-policy samples, using a fresh pair for each CUDA mode."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from cuda_profile import HERE, PAIRED, fingerprint, prepare, profile

N = 9


def inputs_hash(states):
    h = sha256()
    for cells,coords,local in states:
        h.update(cells.tobytes())
        h.update(repr(coords).encode())
        h.update(local.tobytes())
    return h.hexdigest()


def child(mode):
    torch = prepare(mode)
    from alternatives import PolicyLearner, group_wave
    from paired_curriculum import course, CFG
    from common import lines, read
    from block_restore import initial_weights
    sys.path.insert(0,str(PAIRED))
    import paired

    folder = PAIRED/"common/b01"
    pools = read(folder/"maps.json")
    plan = read(folder/"plan.json")
    ref = lines(HERE/"A/scratch/b01/waves.jsonl")[:N]
    assert len(ref) == N
    samples, waves, first = [], [], {}
    left = []

    for side in range(2):
        deck = course.CourseDeck(pools["current"],pools["review"],plan["seed"],pools["extra"])
        learner = PolicyLearner(CFG)
        sample = learner.actions
        logits = learner.logits
        i = 0

        def observe(states):
            nonlocal i
            scores = []

            def capture(batch):
                values = logits(batch)
                scores.append(values.detach().cpu())
                return values

            before = torch.cuda.get_rng_state()
            with patch.object(learner, "logits",capture):
                commands, logp = sample(states)
            if "command" not in first:
                item = dict(inputs=inputs_hash(states),gpu=fingerprint(before),scores=scores[0],
                            choices=commands,wave=wave,offset=learner.commands)
                if side == 0:
                    samples.append(item)
                else:
                    other = samples[i]
                    assert item["inputs"] == other["inputs"] and item["gpu"] == other["gpu"]
                    assert item["offset"] == other["offset"]
                    if "logits" not in first and not torch.equal(other["scores"],scores[0]):
                        first["logits"] = dict(wave=wave, offset=learner.commands,
                            max_abs=float((scores[0]-other["scores"]).abs().max()))
                    if commands != other["choices"]:
                        after = torch.cuda.get_rng_state()
                        j = next(idx for idx,(l,r) in enumerate(zip(other["choices"],commands)) if l!=r)
                        info = dict(wave=wave,step=learner.commands+j+1,parallel_index=j,
                            before_calls=i,inputs=item["inputs"],gpu=item["gpu"],
                            batch_size=len(commands), trials=[])
                        # The entire active batch affects multinomial. Replay both matrices with one state.
                        for record in (other,item):
                            torch.cuda.set_rng_state(before)
                            probs = record["scores"].cuda().log_softmax(1).exp()
                            chosen = probs.multinomial(1)[:,0].tolist()
                            assert chosen == record["choices"] and torch.equal(after,torch.cuda.get_rng_state())
                            info["trials"].append(dict(probabilities=probs[j].tolist(),
                                selected=chosen[j],batch=fingerprint(probs)))
                        torch.cuda.set_rng_state(after)
                        first["command"] = info
            i += 1
            return commands, logp

        with patch.object(learner,"actions",observe):
            for wave in range(1,N+1):
                wanted = min(1024,8192-learner.commands) if learner.commands<8192 else 1024
                if side and mode=="strict":
                    rows = paired.collect_wave(learner,deck,wanted,160-deck.i)
                else:
                    rows = group_wave(learner,deck,wanted,course.CourseRide)
                deck.observe(rows,f"b01/{learner.commands}")
                record = dict(commands=learner.commands,updates=learner.updates,loss=learner.last_loss,
                    tape=fingerprint(rows),weights=initial_weights(learner.net.state_dict()),
                    adam=fingerprint(learner.optim.state_dict()), gpu=fingerprint(torch.cuda.get_rng_state()),
                    shuffle=fingerprint(learner.rng.getstate()))
                if mode=="strict":
                    expected = ref[wave-1]
                    for k in ("commands","updates","weights","adam","gpu","shuffle"):
                        assert record[k] == expected[k], (k,wave)
                if not side:
                    left.append(record)
                else:
                    delta = [k for k in record if record[k] != left[wave-1][k]]
                    waves.append(dict(index=wave,first=left[wave-1],second=record,different=delta))
                    if mode=="strict":
                        assert not delta
                    if "command" in first:
                        break
    return dict(mode=mode,config=profile(torch),waves=waves,first=first,checked_calls=i,
                collector_pair="E-0102 / E-0104" if mode=="strict" else "E-0102 / E-0102")


def parent():
    from cuda_profile import guard
    sys.addaudithook(guard)
    root = HERE/"trace"
    root.mkdir(exist_ok=True)
    spec = dict(max_waves=N,seed=95002,map_seed=101002,device="cuda",
        modes=["legacy","strict"],source=sha256(Path(__file__).read_bytes()).hexdigest(),
        registration=sha256((HERE/"registration.json").read_bytes()).hexdigest(),
        comparison="same RNG and batch through first action difference, strict also versus run A")
    settings = root/"config.json"
    if settings.exists():
        assert json.loads(settings.read_bytes())==spec
    else:
        settings.write_text(json.dumps(spec, indent=2),encoding="utf-8")
    for mode in spec["modes"]:
        output = root/f"{mode}.json"
        if output.exists():
            continue
        result = subprocess.run([sys.executable,"-B","-X","utf8",__file__,mode],stdout=subprocess.PIPE,check=True)
        record = json.loads(result.stdout)
        with output.open("x", encoding="utf-8") as file:
            json.dump(record,file,indent=2)
        print(mode,len(record["waves"]),record["first"],flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        parent()
    else:
        print(json.dumps(child(sys.argv[1])))
