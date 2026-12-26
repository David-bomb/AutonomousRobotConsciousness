"""V-AUDIT-1. Compare frozen physical probabilities on the same T01-held views."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = HERE.parent / "runs"
sys.path[:0] = [str(HERE.parent), str(ROOT / "results/E-0018"), str(ROOT)]
import torch
from policy_impl import Model


def main():
    torch.set_num_threads(1)
    held = set(sum(json.loads((RUN / "W-LOCK/split.json").read_bytes())["held"], []))
    records = [json.loads(row) for row in (RUN / "W01t/observations.jsonl").read_text().splitlines()]
    panel = [r for r in records if r["i"] in held and r["available"]]
    original = torch.load(RUN / "W03/frozen.pt", weights_only=True, map_location="cpu")
    data = torch.tensor([r["x"] for r in panel])
    base = torch.tensor([r["base"] for r in panel])
    model = Model().eval().requires_grad_(False)
    model.load_state_dict(original)
    before = (model(data, base)[0] / .65).softmax(-1)
    results = {}
    for u in (8, 16, 32):
        state = torch.load(RUN / "W04t" / f"rl-{u:02}.pt", weights_only=True, map_location="cpu")
        changed = [k for k in state if not torch.equal(state[k], original[k])]
        model.load_state_dict(state)
        after = (model(data, base)[0] / .65).softmax(-1)
        difference = (after-before).abs()
        pos = int(difference.flatten().argmax()) // 8
        results[u] = dict(tensors=changed, views=len(panel), max_probability_change=float(difference.max()),
                          same_input=dict(name=panel[pos]["name"], t=panel[pos]["t"], before=before[pos].tolist(),
                                          after=after[pos].tolist()), changed_argmax=int((after.argmax(1)!=before.argmax(1)).sum()))
        assert changed and all(s.startswith("adjust.") for s in changed) and difference.max() > 0
    with (HERE / "V-AUDIT-1-weights.json").open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({u: [r["views"], r["max_probability_change"], r["changed_argmax"]] for u,r in results.items()}))


if __name__ == "__main__":
    main()
