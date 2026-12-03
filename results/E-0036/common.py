import json
import os
from pathlib import Path
import subprocess
import sys

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from policy_impl import Actor, BlindView, HERE, I02, MOVES, Network, R, ROOT, initial, sha, tensors
from maze.environment import Environment, Status
from maze.levels import Level
sys.path.remove(str(HERE))
sys.path.insert(0,str(HERE))

RUNS=HERE/"runs"
BANKS={
    "train":(R/"E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
    "dev":(R/"E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")
}
KEYS=("features","prior","valid","bounded","kind","optimal","descend")


def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(v) for v in p.read_text(encoding="utf-8-sig").splitlines()]


def log(p,obj):
    with p.open("a",encoding="utf-8") as f:
        f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+"\n")


def bank(split):
    p,h=BANKS[split]
    if sha(p)!=h:
        raise ValueError(f"{split} hash differs")
    return {r["name"]:r for r in lines(p)}


def partition(data,count=18):
    groups={}
    rng=np.random.default_rng(3601)
    for f in sorted({r["family"] for r in data.values()}):
        names=sorted(n for n,r in data.items() if r["family"]==f)
        groups[f]=rng.permutation(names).tolist()
    return {k:[(n,f) for f,v in groups.items() for n in v[lo:hi]] for k,lo,hi in
            (("pilot",0,2),("hold",2,6),("fit",6,6+count),("rl",24,None))}


def env_for(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def load_net(path=None):
    if path is None:
        return initial()
    net=Network()
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval()


def temp():
    cmd=["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd,text=True,timeout=10).splitlines()[0])


def start_cuda():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1.,(512*1024**2)/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()


def device_info():
    reserved=torch.cuda.max_memory_reserved()
    if reserved>512*1024**2:
        raise RuntimeError("CUDA reserve exceeded")
    return dict(device=torch.cuda.get_device_name(),reserved=reserved,allocated=torch.cuda.max_memory_allocated())


def physical(net,panel):
    with torch.no_grad():
        t,m=net(*panel)
        t,m=t/.75,m/.75
        mixture=(t.softmax(-1).unsqueeze(-1)*m.softmax(-1)).sum(-2)
        action=m[torch.arange(len(t),device=t.device),t.argmax(-1)].argmax(-1)
        return mixture,action


def update_delta(before,after,start,net):
    vec=torch.nn.utils.parameters_to_vector([p for p in net.parameters() if p.requires_grad]).detach()
    change=(after[0]-before[0]).abs().amax(-1)
    return dict(weight_delta=float((vec-start).norm()),max_probability_delta=float(change.max()),
                changed_prob=int((change>1.e-7).sum()),changed_commands=int((after[1]!=before[1]).sum()),n=len(change))
