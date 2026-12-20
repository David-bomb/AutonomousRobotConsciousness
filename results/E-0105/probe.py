"""Repeat exactly the same GRPO minibatch and each convolution VJP, without sampling."""
import sys
from unittest.mock import patch

from cuda_profile import HERE, PAIRED, ORIGINAL, prepare, profile, fingerprint
mode = sys.argv[1]
torch = prepare(mode)
from alternatives import PolicyLearner, group_wave
from paired_curriculum import course, CFG
from common import read, lines, digest
from block_restore import initial_weights

trials = 20
folder = PAIRED/"common/b01"
model = PolicyLearner(CFG)
config = profile(torch)
assert initial_weights(model.net.state_dict()) == read(PAIRED/"registration.json")["initial_tensors"]
pools = read(folder/"maps.json")
plan = read(folder/"plan.json")
assert digest(folder/"maps.json") == plan["maps"]
deck = course.CourseDeck(pools["current"],pools["review"],plan["seed"],pools["extra"])
evidence = HERE / "probe" / mode
course.register(evidence/"config.json",dict(code=digest(HERE/"probe.py"),cuda=digest(HERE/"cuda_profile.py"),
    mode=mode,config=config,trials=trials,seed=plan["seed"],maps=plan["maps"],batch=CFG["batch"],
    source=digest(PAIRED/"registration.json"),first_wave="first original 1024-command threshold"))

data = []
with patch.object(model,"fit",lambda rows,epochs: data.extend(rows)):
    sampled = group_wave(model,deck,1024,course.CourseRide)
assert sampled == lines(ORIGINAL/"scratch/b01/train.jsonl")[:len(sampled)]
model.rng.shuffle(data)
part = data[:CFG["batch"]]
assert any(r[3] for r in part)
initial = {k:v.clone() for k,v in model.net.state_dict().items()}


def capture(layer, args, output):
    x = args[0].detach()
    output.register_hook(lambda grad: saved.update({layer:(x,grad.detach())}))


def compare(seq):
    first = seq[0]
    return dict(unique=len(set(fingerprint(v) for v in seq)), first=fingerprint(first),
                max_abs=max(float((v-first).abs().max()) for v in seq),
                max_unequal=max(int((v!=first).sum()) for v in seq))


saved = {}
handles = [layer.register_forward_hook(capture) for layer in model.net.layers]
losses, grads, weights = [], {}, {}
for trial in range(trials):
    model.net.load_state_dict(initial)
    model.optim.state.clear()
    model.optim.zero_grad(set_to_none=True)
    loss = model.actor_loss(part)
    losses.append(loss.detach().cpu())
    loss.backward()
    if trial == 0:
        for h in handles:
            h.remove()
    for name,p in model.net.named_parameters():
        grads.setdefault(name,[]).append(p.grad.detach().cpu())
    model.grad()
    for name,p in model.net.named_parameters():
        weights.setdefault(name,[]).append(p.detach().cpu())

model.net.load_state_dict(initial)
isolated = {}
for i,layer in enumerate(model.net.layers):
    x,dy = saved[layer]
    results = []
    for _ in range(trials):
        with torch.no_grad():
            dx,dw,db = torch.ops.aten.convolution_backward.default(
                dy,x,layer.weight,[layer.out_channels],layer.stride,layer.padding,layer.dilation,
                False,[0,0],layer.groups,[i>0, True, True])
        results.append((dx.cpu() if i else None,dw.cpu(),db.cpu()))
    isolated[str(i)] = dict(input=fingerprint(x),grad_output=fingerprint(dy),
        kernel=fingerprint(layer.weight), weight=compare([r[1] for r in results]),
        bias=compare([r[2] for r in results]), dx=compare([r[0] for r in results]) if i else None)
summary = dict(episodes=len(sampled),steps=len(data),nonzero=sum(r[3]!=0 for r in part),
    first_batch=fingerprint([(fingerprint(course.trainer.tensors([r[0]])),*r[1:]) for r in part]),
    loss=compare(losses),grads={k:compare(v) for k,v in grads.items()},
    weights={k:compare(v) for k,v in weights.items()},isolated=isolated)
course.register(evidence/"result.json",summary)
print(mode, "loss",summary["loss"]["unique"],"batch",summary["first_batch"][:12])
for k in grads:
    g = summary["grads"][k]
    print(k,g["unique"],g["max_unequal"],g["max_abs"],"updated",summary["weights"][k]["unique"])
for k,v in isolated.items():
    print(k, {t:v[t]["unique"] for t in ("weight","bias","dx") if v[t]})
