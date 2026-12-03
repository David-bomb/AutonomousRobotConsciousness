"""FL05. For the independent reviewer after publication of freeze.json."""
from experiment import BANKS, HERE, RUNS, bank, env_for, lines, load, log, save
from policy_impl import BlindView, MOVES, load_policy, sha
from maze.environment import Status


def main():
    freeze = load(HERE/"freeze.json")
    for path, digest in freeze["files"].items():
        if sha(HERE/path)!=digest:
            raise ValueError(f"Frozen file differs: {path}")
    rows = bank("dev")
    ref = {r["name"]:r for r in lines(RUNS/"FL04G/episodes.jsonl")}
    if set(ref)!={r["name"] for r in rows} or len(ref)!=100:
        raise ValueError("Invalid dev reference")
    out = RUNS/"FL05"
    out.mkdir(exist_ok=False)
    save(out/"inputs.json",dict(dev=BANKS["dev"][1],freeze=sha(HERE/"freeze.json")))
    exact = success = 0
    for row in rows:
        env, policy = env_for(row),load_policy(HERE/freeze["weights"])
        seq = []
        while env.status is Status.RUNNING:
            a = policy(BlindView.observe(env.view))
            seq.append(str(MOVES.index(a)))
            env.step(a)
        r = dict(name=row["name"],status=env.status.name,steps=env.steps,moves="".join(seq))
        r["exact"] = all(r[k]==ref[r["name"]][k] for k in ("status","steps","moves"))
        exact += r["exact"]
        success += env.status is Status.SUCCESS
        log(out/"episodes.jsonl",r)
    save(out/"summary.json",dict(n=len(rows),exact=exact,success=success))
    if exact!=100:
        raise ValueError("FL05 differs")


if __name__=="__main__":
    main()
