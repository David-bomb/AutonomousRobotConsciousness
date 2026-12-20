"""Reproducible scratch GRPO. Execute only the open E-0102 train_arm path."""
import argparse
import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

from cuda_profile import HERE, ORIGINAL, PAIRED, PROJECT, prepare, profile, require_strict, fingerprint


def learner_hashes(learner, torch):
    from block_restore import initial_weights
    return dict(commands=learner.commands, updates=learner.updates, last_loss=learner.last_loss,
                weights=initial_weights(learner.net.state_dict()), adam=fingerprint(learner.optim.state_dict()),
                shuffle=fingerprint(learner.rng.getstate()), cpu=fingerprint(torch.get_rng_state()),
                gpu=fingerprint(torch.cuda.get_rng_state()))


def schedule_hash(deck, covered):
    return fingerprint(dict(i=deck.i, rng=deck.rng.getstate(), seen=covered,
        queues={k:[r["name"] for r in q] for k,q in deck.queues.items()},
        short=[r["name"] for r in deck.short_queue], used_short=deck.used_short,
        weak=deck.weak, retries=deck.retries))


class PlannedCut(Exception):
    pass


def run(label, resume, cut):
    torch = prepare()
    from paired_curriculum import course, CFG, curriculum, source_hashes, expected_registration
    from common import SEED, read, digest, append, resume_lines
    from alternatives import GROUP, TEMPERATURE
    root = HERE / label
    if root.exists() != resume:
        raise ValueError("A fresh run needs an unused name. Use --resume only with existing evidence.")
    if resume and not (root/"run.json").is_file():
        raise ValueError("Missing original run settings")
    spec = importlib.util.spec_from_file_location("e102_driver",ORIGINAL/"compare.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.HERE = root
    blocks, archived = curriculum()
    expected = expected_registration()
    sources = source_hashes()
    if sources != expected["sources"] or archived != expected["archived_blocks"]:
        raise ValueError("Code or training pools differ from E-0102 with its registered repairs")
    assert len(blocks) == 12 and SEED == 95002 and CFG == expected["cfg"] and GROUP == 4 and TEMPERATURE == .25
    require_strict(torch)
    sources.update({p.relative_to(PROJECT).as_posix():digest(p) for p in
                    (Path(__file__),HERE/"cuda_profile.py",ORIGINAL/"registration.json",
                     HERE.parent/"E-0095/data/manifest.json")})
    registration = HERE/"registration.json"
    initial = read(PAIRED/"registration.json")["initial_tensors"]
    course.register(registration,dict(experiment="E-0105",cfg=CFG,seed=SEED,shuffle=SEED+1,
        initial=initial,device=profile(torch),group=GROUP,temperature=TEMPERATURE,epochs=2,
        clip=[.8,1.2],start="fresh random weights, empty Adam",source="E-0102 scratch",
        reward=course.previous.NAME,reference="physical shortest feasible finish",
        budget=course.BUDGET,stop="12 blocks, each at least 8192 commands plus current pool coverage",
        blocks=[dict(phase=phase,seed=seed,pool_sizes=list(map(len,pools)),
                     signature=fingerprint(pools)) for phase,seed,pools in blocks],
        stage="E-0095: all before and b01-b05, stage 6 only b06-b12",
        dev="E-0018, last frozen network only, 100 greedy rides",
        acceptance="equal waves, training records, weights, Adam, RNG, retries, stage and dev actions",
        replication="separate processes A and B, restart B after first five waves in b01",
        sources=sources,archives=archived))
    run_spec = dict(label=label,registration=digest(registration))
    course.register(root/"run.json",run_spec)
    driver.event(root,"process",dict(pid=os.getpid(),resume=resume,cut=cut))
    train, snapshot = course.train, course.trainer.snapshot
    trace = {}

    def record_block(learner,current,prior,extra,weak,folder,seed,method):
        require_strict(torch)
        start = learner_hashes(learner,torch)
        if folder.name == "b01":
            assert start["weights"] == initial and not learner.optim.state and not learner.commands
        manifest = folder/"initial.json"
        if (folder/"plan.json").exists() and not manifest.is_file():
            raise ValueError("Missing determinism and initial state binding")
        course.register(manifest,dict(registration=run_spec["registration"],start=start,
                                      pools=fingerprint([current,prior,extra])))
        trace.clear()
        for row in resume_lines(folder/"waves.jsonl"):
            if row["commands"] in trace:
                raise ValueError("Repeated wave counter")
            trace[row["commands"]] = row
        result = train(learner,current,prior,extra,weak,folder,seed,method)
        last = trace[learner.commands]
        assert all(last[k]==v for k,v in learner_hashes(learner, torch).items())
        assert last["tape"] == digest(folder/"train.jsonl")
        return result

    def record_wave(path,learner,deck,covered,steps,records_size,*,initial):
        require_strict(torch)
        if not learner.optim.state or not all(v["exp_avg"].is_cuda and v["exp_avg_sq"].is_cuda
                                               for v in learner.optim.state.values()):
            raise RuntimeError("Adam is not running on CUDA")
        row = dict(**learner_hashes(learner,torch),local=steps,groups=deck.i,
                   draws=schedule_hash(deck,covered),tape=digest(path.parent/"train.jsonl"))
        if learner.commands in trace:
            if row != trace[learner.commands]:
                raise RuntimeError("Replayed wave differs from pre-crash evidence")
        else:
            append(path.parent/"waves.jsonl",row)
            trace[learner.commands] = row
        snapshot(path,learner,deck,covered,steps,records_size,initial=initial)
        if cut and path.parent.name=="b01" and len(trace)==5:
            course.register(root/"cut.json",dict(wave=row,checkpoint=digest(path)))
            driver.event(path.parent,"planned-cut",dict(commands=learner.commands,updates=learner.updates))
            raise PlannedCut

    if resume and (root/"cut.json").is_file():
        boundary = root/"scratch/b01/state.pt.gz"
        saved = read(root/"cut.json")
        if not (root/"restart.json").exists():
            if digest(boundary)!=saved["checkpoint"]:
                raise ValueError("Planned restart has a different checkpoint")
            course.register(root/"restart.json",dict(pid=os.getpid(),checkpoint=digest(boundary)))
    with patch.object(course,"note",driver.event), patch.object(course,"train",record_block), \
            patch.object(course.trainer,"snapshot",record_wave):
        try:
            weights = driver.train_arm("scratch",blocks,course.bank("stage"))
        except PlannedCut:
            return
    assert weights == root/"scratch/b12/weights.pt"
    outcome = read(root/"scratch/dev/result.json")
    assert outcome["episodes"] == 100
    course.register(root/"done.json",dict(weights=digest(weights),finishes=outcome["successes"],
                                         dev=digest(root/"scratch/dev/rides.json")))
    driver.event(root,"complete",read(root/"done.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label",choices=("A","B"))
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--resume",action="store_true")
    modes.add_argument("--cut",action="store_true")
    args = cli.parse_args()
    if args.cut and args.label!="B":
        cli.error("Only B has a planned interruption")
    run(args.label,args.resume,args.cut)
