import json
from pathlib import Path
import numpy as np

RUN = Path(__file__).resolve().parent/"runs"


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def condition(records,vectors):
    measures = np.array([r["integral"] for r in records])
    samples = np.array([r["sample"] for r in records])
    interior = (measures>1e-12)&(measures<1-1e-12)
    tr = np.array([r["gradient_trace_reduction"] for r in records])
    return dict(pairs=len(records),rich_wins=sum(r["rich_success"] for r in records),
                official_wins=sum(r["real_success"] for r in records),interior=int(interior.sum()),
                interior_fraction=interior.mean(),mean_p=measures.mean(),mean_sample=samples.mean(),
                marginal_binary_stock_variance=np.mean(measures*(1-measures)),
                conditional_gradient_trace=tr.mean(),conditional_gradient_trace_interior=tr[interior].mean() if interior.any() else None,
                measured_expected_gradient_trace=vectors[:,1].var(axis=0,ddof=1).sum(),
                measured_sample_gradient_trace=vectors[:,2].var(axis=0,ddof=1).sum(),
                mean_aux_sample_error=float(np.mean(samples-measures)),
                native_commands=sum(r["native_steps"] for r in records),rich_commands=sum(r["rich_steps"] for r in records),
                native_decisions=sum(r["actions_native"] for r in records),rich_decisions=sum(r["actions_rich"] for r in records))


def main():
    phases = [RUN/"ST69-P",RUN/"ST69-T"]
    examples = sum((rows(p/"examples.jsonl") for p in phases),[])
    calls = sum((rows(p/"calls.jsonl") for p in phases),[])
    completed = sum((rows(p/"episodes.jsonl") for p in phases),[])
    assert len(calls)==len(completed)==len({r["id"] for r in calls})==576
    assert {r["id"] for r in completed}=={r["id"] for r in calls}
    out = {}
    for arm in ("integral","single"):
        rec = [r for r in examples if r["arm"]==arm]
        assert [(r["batch"],r["item"]) for r in rec]==[(b,i) for b in range(1,25) for i in range(6)]
        vs = np.concatenate([np.load(phases[b>4]/f"grad-{arm}-{b:02}.npy").astype(float) for b in range(1,25)])
        out[arm] = {"all":condition(rec,vs),"first":condition(rec[:6],vs[:6])}
    pair_rows = [[r for r in examples if r["arm"]==a] for a in ("integral","single")]
    assert all((u["name"],u["stock"])==(v["name"],v["stock"]) for u,v in zip(*pair_rows))
    indexed = {r["id"]:r for r in completed}
    for item in range(6):
        for kind in ("native","rich"):
            assert indexed[f"integral-01-{item}-{kind}"]["moves"]==indexed[f"single-01-{item}-{kind}"]["moves"]
    with (RUN/"gradient-statistics.json").open("x",encoding="utf-8") as f:
        json.dump(dict(physical_calls=len(calls),matched_map_and_draw=True,first_batch_matched_tapes=True,arms=out),f,indent=2)


if __name__=="__main__":
    main()
