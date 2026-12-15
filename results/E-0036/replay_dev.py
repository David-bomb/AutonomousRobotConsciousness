"""TB06 reproduces TB04 through the public current-view interface on E-0018 dev."""
from common import BANKS, RUNS, BlindView, MOVES, Status, bank, env_for, lines, log, read, save, sha
from policy_impl import load_policy


def main():
    data=bank("dev")
    ref=RUNS/"TB04/episodes.jsonl"
    weight=RUNS/"TB03t/step-10.pt"
    if sha(weight)!=read(RUNS/"TB04/manifest.json")["weights"] or sha(ref)!=read(RUNS/"TB04/summary.json")["artifacts"]["episodes.jsonl"]:
        raise ValueError("Reference or weights changed")
    reference={r["name"]:r for r in lines(ref)}
    if set(reference)!=set(data) or len(data)!=100:
        raise ValueError("Expected fixed dev hundred")
    out=RUNS/"TB06"
    out.mkdir(exist_ok=False)
    save(out/"inputs.json",dict(dev=BANKS["dev"][1],reference=sha(ref),weights=sha(weight)))
    exact=success=0
    for name,row in data.items():
        env,actor=env_for(row),load_policy(weight)
        seq=[]
        while env.status is Status.RUNNING:
            action=actor(BlindView.observe(env.view))
            seq.append(str(MOVES.index(action)))
            env.step(action)
        r=dict(name=name,moves="".join(seq),status=env.status.name,steps=env.steps)
        r["exact"]=all(r[k]==reference[name][k] for k in ("moves","status","steps"))
        exact+=r["exact"]
        success+=env.status is Status.SUCCESS
        log(out/"episodes.jsonl",r)
    save(out/"summary.json",dict(exact=exact,n=len(data),success=success))
    if exact!=100:
        raise RuntimeError("Independent public replay differs")


if __name__=="__main__":
    main()
