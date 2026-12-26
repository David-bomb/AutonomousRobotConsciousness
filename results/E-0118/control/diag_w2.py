"""External W2 diagnostic. One shared forward without optimizer, no new trips or output files."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import zlib

PIN = "b4d2815498404f48e2200fb40dc5185c92b7962ae7d21937411ab09f5237ca7b"
CHECKER = "f81bbfb26f819838a6c08be38c3ebbdfabcd5c4590924149837995cfa33d4100"
START = "d80b5df658992cb3e7bbd56a89c7e7baaf26d1656d690aa9c435a2722924dc90"
SUPPORT = "5fad4929b9704b6e406ca7ccd84a49ae739e26b8d633f5ca56106faa07e7f47c"
SOURCES = ["6bc0a08dfb33d08e15abb07f17a8699dcde7abb8eefb496df07f6619e6f09b18","82f6993089e731be369c072562bb0dd7f0bcafad67e56b315b22d735e4778dec"]
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "exec" / "alpha"
CODE = WORK / "code" / "r024"
D = ROOT.parents[1]

def checked(p):
    assert p.is_absolute() and p.resolve() == p and ".." not in p.parts
    assert not any(t.is_symlink() or t.is_junction() for t in (p,*p.parents))
    if p.is_file():
        assert p.stat().st_nlink == 1
    return p

def sha(p):
    with checked(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def bound(p, expected):
    assert sha(p) == expected
    return json.loads(p.read_bytes())

def setup(triple, gates):
    assert __debug__ and ROOT.name == "E-0118" and triple in ("card", "family")
    assert len(set(gates)) == len(gates) == 3 and all(re.fullmatch("[0-9a-f]{64}",h) for h in gates)
    assert sys.flags.hash_randomization == 0 and sys.flags.safe_path and sys.dont_write_bytecode
    assert not sys.flags.ignore_environment and sys.flags.no_user_site
    assert all(p and (Path(p).resolve().is_relative_to(D/"venv") or
                     Path(p).resolve().is_relative_to(Path(sys.base_prefix).resolve())) for p in sys.path)
    names = [triple + "-" + c for c in ("pair", "ce", "mix")]
    bases = ["m-plain","bank-k2","bank-r2","support-2"]
    allowed = [CODE, WORK/"data/learn"] + [WORK/"runs"/k for k in bases+names]
    allowed += [WORK/"gates"/k for k in bases+names+["start-2"]]
    opened = set()
    def guard(event, args):
        if event not in ("open","os.listdir","os.scandir","os.remove","os.mkdir","os.rename","os.rmdir","os.truncate"):
            return
        writing = event not in ("open","os.listdir","os.scandir") or (
            event == "open" and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT))
        for x in (args[:2] if event == "os.rename" else args[:1]):
            if not isinstance(x,(bytes,str)):
                continue
            p = Path(os.path.abspath(os.fsdecode(x)))
            if not p.is_relative_to(D) or p.is_relative_to(D/"venv"):
                continue
            if writing or not any(p.is_relative_to(f) for f in allowed):
                raise PermissionError(str(p))
            if p.name == "state.pt" and not p.is_relative_to(WORK/"runs/m-plain"):
                raise PermissionError("child state")
            checked(p)
            if event == "open" and p.is_file():
                opened.add(p.relative_to(D).as_posix())
    sys.addaudithook(guard)
    files = bound(CODE/"pin.json", PIN)["files"]
    assert set(files)|{"pin.json"} == {p.relative_to(CODE).as_posix() for p in checked(CODE).rglob("*") if checked(p).is_file()}
    for k,h in files.items():
        assert sha(CODE/k) == h
    recipe = json.loads((CODE/"recipe.json").read_bytes())
    assert all(os.environ.get(k) == v for k,v in recipe["cuda"].items())
    sys.path.insert(0,str(CODE))
    import scope113 as s
    assert s.WORK == WORK and s.CODE == CODE and s.D == D
    s.ROLE, s.LOCK, s.CONFIG = "diagnostic", PIN, recipe
    s.space()
    return names, opened

def first_rows(names, gates, parent, serial, serial_profile):
    import scope113 as s
    from origin117 import approved
    first = []
    for name, gate_hash in zip(names, gates, strict=True):
        gate = approved(name,gate_hash,CHECKER)
        run = WORK/"runs"/name
        cfg = bound(run/"registration.json",gate["registration"])
        assert cfg["cuda"] == serial_profile
        assert cfg["arm"] == name and cfg["code"] == PIN and cfg["architecture"] == "direction"
        assert cfg["initial"]["model"] == parent["model"] and cfg["parent"] == parent == gate["source"]
        assert cfg["inputs"] == SOURCES == gate["inputs"] and cfg["permit"] == START == gate["selection"]
        assert cfg["release"] == SUPPORT == gate["release"] and cfg["support"] == s.sha(s.pack(serial))
        attempt, = checked(run/"attempts").iterdir()
        meta = bound(attempt/"meta.json",gate["meta"])
        assert meta["registration"] == gate["registration"] and meta["files"] == gate["files"]
        assert meta["parts"]["model"] == gate["model"]
        path = attempt/"groups.z"
        assert sha(path) == meta["files"]["groups.z"]
        tape = json.loads(zlib.decompress(path.read_bytes()))
        assert len(tape) == 512 and s.sha(s.pack([r["draw"] for r in tape])) == gate["report"]["draws"]
        row = tape[0]
        assert {k:v for k,v in row["initial"].items() if k!="vectors"} == gate["first"]
        assert not first or row["draw"] == first[0]["draw"]
        first.append(row)
    return first

def analytic(z, a, w, bad, frac):
    import numpy as np
    dz = np.zeros_like(z)
    ls = []
    assert z.shape == (128,8) and np.isfinite(z).all()
    for i,(line,y,weight,n) in enumerate(zip(z,a,w,bad,strict=True)):
        y,n = int(y),int(n)
        assert 0 <= y < 8 and ((i<120 and n == -1) or (i>=120 and 0<=n<8 and n!=y))
        assert .85 <= weight <= 1
        peak = max(line)
        exps = [math.exp(u-peak) for u in line]
        den = math.fsum(exps)
        ce = (peak-line[y])+math.log(den)
        dc = np.array(exps)/den
        dc[y] -= 1
        dp = np.zeros(8)
        side = 0.
        if n>=0:
            delta = line[n]-line[y]
            side = max(0,delta)+math.log1p(math.exp(-abs(delta)))
            dp[n] = math.exp(min(delta,0))/(1+math.exp(-abs(delta)))
            dp[y] = -dp[n]
        alpha = 1. if i<120 else 0. if i<124 else frac
        scale = float(weight)/128
        dz[i] = scale*(alpha*dc+(1-alpha)*dp)
        ls.append(scale*(alpha*ce+(1-alpha)*side))
    return math.fsum(ls), dz

def lookup_conv(z):
    wave = [z.grad_fn]
    seen = set()
    while wave:
        f = wave.pop()
        if f in seen:
            continue
        seen.add(f)
        wave += [node for node,_ in f.next_functions if node is not None]
    op, = [p for p in seen if p.name().startswith("ConvolutionBackward")]
    return op

def collapse(expanded):
    import numpy as np
    a = expanded.reshape(6,9,9)
    return np.stack([a[:,:,j].sum(-1) for j in ([4],[1,3,5,7],[0,2,6,8])],-1)

def reduce_double(image,dy,check):
    import numpy as np
    assert image.shape==(128,9,64,64) and dy.shape==(128,6,64,64)
    assert np.isfinite(dy).all() and dy.dtype==np.float64
    # Cross-correlation in the forward pass. Outside the image x is exactly zero.
    data = np.pad(image,((0,0),(0,0),(1,1),(1,1)))
    weight = np.empty((6,9,3,3),np.float64)
    for j in range(3):
        for i in range(3):
            block = data[:,:,j:j+64,i:i+64]
            weight[:,:,j,i] = np.einsum("nchw,nohw->oc",block,dy,dtype=np.float64,optimize=False)
    summary = collapse(weight)
    errors = {}
    for idx in check:
        out,ch,kind = np.unravel_index(int(idx),summary.shape)
        group = [[4],[1,3,5,7],[0,2,6,8]][kind]
        count = sum(data[:,ch,v//3:v//3+64,v%3:v%3+64] for v in group)
        terms = (count*dy[:,out]).ravel()
        nonzero = terms[terms!=0.]
        total = math.fsum(nonzero)
        scale = max(1.,math.fsum(abs(nonzero)))
        error = abs(total-summary[out,ch,kind])
        assert error <= 1e-12*scale
        errors[int(idx)] = [len(nonzero),float(total),float(scale),float(error)]
    return summary, errors

def residual(arr):
    import numpy as np
    a,b,c = arr
    assert (a.shape == b.shape == c.shape and a.dtype==b.dtype==c.dtype==np.float64 and
            all(np.isfinite(v).all() for v in arr))
    return c - (a+b)*.5

def measures(r):
    import numpy as np
    assert np.isfinite(r).all()
    return dict(max_abs=float(abs(r).max()),l2=math.sqrt(math.fsum((r*r).ravel())),
                over=int((abs(r)>=1e-7).sum()))

def study_first(triple, gates):
    names, opened = setup(triple,gates)
    import scope113 as s
    import pairfit117 as pf
    import snap
    import torch
    import numpy as np

    for m in (pf,s,snap):
        assert Path(m.__file__).resolve() == CODE/(m.__name__+".py")
    permit,cfg,item = pf.binding(2,"m-plain",START,CHECKER)
    assert cfg["cuda"] == s.cuda()
    binding = permit["parent"]
    parent = snap.load(item)["model"]
    assert snap.fingerprint(parent) == binding["model"]
    banks = pf.open_banks(2,permit,SOURCES,CHECKER)
    support = pf.approved("support-2",SUPPORT,CHECKER)
    serial = bound(WORK/"runs/support-2/support.json",support["support"])
    assert support["eligible"] and support["parent"] == binding
    policy = pf.ViewPolicy("direction")
    net = policy.net
    net.load_state_dict(parent,strict=True)
    assert snap.fingerprint(net.state_dict()) == binding["model"]
    maps = {m.name:m for m in pf.bank("learn",pf.LEARN)}
    stream,fetch,course = pf.study(banks,maps,policy,names[0],2)
    course["agreements"] = serial["agreements"]
    assert serial == dict(code=PIN,arm="support-2",permit=START,parent=binding,inputs=SOURCES,
                          checker=CHECKER,seed=s.SEED,learn=pf.LEARN,window=2,**course)
    saved = first_rows(names,gates,binding,course,cfg["cuda"])
    draw,common,defaults = stream.deal()
    for row in saved:
        assert s.pack([draw,common,defaults]) == s.pack([row["draw"],row["common"],row["defaults"]])
    assert len(draw)==128 and [r[0] for r in draw]==["ks"]*64+["rs"]*56+["kp"]*4+["rp"]*4
    x,a,w,b = zip(*(fetch(*u) for u in draw),strict=True)
    labels,weights,bad = (torch.tensor(seq,device="cuda",dtype=kind)
        for seq,kind in zip((a,w,b),(torch.long,torch.float32,torch.long),strict=True))
    batch = policy.batch(x)
    net.train()
    z = net(*batch)
    z.retain_grad()
    assert all(snap.fingerprint(z)==r["initial"]["logits"] for r in saved)
    op = lookup_conv(z)
    def cpu(t):
        return t.detach().cpu().numpy().astype(np.float64,copy=True)
    image = cpu(op._saved_input)
    assert np.isin(image,[0,1]).all()
    assert np.array_equal(image[:,0],cpu(batch[0])==1)
    hooks = []
    def grab(gi,go):
        assert len(go)==1 and tuple(gi[1].shape)==(6,9,3,3)
        hooks.append((cpu(go[0]),cpu(gi[1])))
    h = op.register_hook(grab)
    reports, dz, kernels = [], [], []
    for i,(arm,row,frac) in enumerate(zip(names,saved,(0.,1.,.5),strict=True)):
        net.zero_grad(set_to_none=True)
        z.grad = None
        value = pf.objective(z,labels,weights,bad,arm)
        value.backward(retain_graph=i<2)
        assert len(hooks)==i+1 and value.item()==row["loss"]
        grad = {n:p.grad for n,p in net.named_parameters()}
        assert snap.fingerprint(grad)==row["initial"]["raw"]
        assert sum(p.numel() for p in grad.values()) == 33605
        assert {n:t.detach().cpu().contiguous().numpy().tobytes().hex() for n,t in grad.items()}==row["initial"]["vectors"]
        loss,analytic_dz = analytic(cpu(z),cpu(labels),cpu(weights),cpu(bad),frac)
        dz.append(cpu(z.grad))
        kernels.append(cpu(grad["kernel"]))
        reports.append(dict(arm=arm,raw=snap.fingerprint(grad),loss=row["loss"],analytic=float(loss),
                     loss_error=float(abs(value.item()-loss)),dz=measures(dz[-1]-analytic_dz),
                     dy=snap.fingerprint(torch.from_numpy(hooks[-1][0])),
                     dw=snap.fingerprint(torch.from_numpy(hooks[-1][1]))))
    h.remove()
    assert snap.fingerprint(net.state_dict()) == binding["model"]
    dy = [t[0] for t in hooks]
    dw = [collapse(t[1]) for t in hooks]
    raw = residual(kernels)
    affected = [int(i) for i in np.flatnonzero(abs(raw)>=1e-7)]
    if triple=="card":
        assert affected == [2,29,82,109,136,137]
    accurate = []
    for i in range(3):
        res,errors = reduce_double(image,dy[i],affected)
        accurate.append(res)
        reports[i].update(fsum=errors,conv_error=measures(dw[i]-res),group_error=measures(kernels[i]-dw[i]))
    metrics = {name:measures(residual(arr)) for name,arr in
               (("dz",dz),("dy",dy),("kernel",kernels),("grouped_dw",dw),("reduced",accurate))}
    metrics["grouping_only"] = measures(raw-residual(dw))
    metrics["conv_only"] = measures(residual(dw)-residual(accurate))
    ok = (all(r["loss_error"]<1e-6 and r["dz"]["max_abs"]<1e-7 for r in reports)
          and all(r["group_error"]["max_abs"]<1e-7 for r in reports)
          and metrics["dz"]["max_abs"]<1e-7 and metrics["reduced"]["max_abs"]<1e-7
          and (not affected or (metrics["reduced"]["l2"]*10<=metrics["kernel"]["l2"]
                               and metrics["grouping_only"]["max_abs"]<1e-7)))
    record = dict(triple=triple, source=PIN, parent=binding["model"], gates=gates, events=reports,
                  draw=s.sha(s.pack(draw)),logits=snap.fingerprint(z),metrics=metrics,
                  original_kernel_check=not affected,affected=affected,diagnostic=ok,
                  opened=sorted(opened),cuda=cfg["cuda"])
    print("VJP "+s.pack(record).decode("utf-8"),flush=True)
    assert ok

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    study_first(sys.argv[1],sys.argv[2:])
