"""Pinned online replay dependencies. Loads registered functions without invoking historical entry points."""
import ast
from collections import defaultdict
import io
import os
import random
import sys
import types
from pathlib import Path
import zipfile
from archive108 import (I,D,F,G,H,R,N,Q,BR,STEPS,ARMS,DEV,PEAK,DATA,ROOT,
    check,verify,parent,normalize,read,sha,pack,name,digest,old_state)
SEED=95002
MARK="c80fa3813d9587eafe12ed62c3ce0983b814a6edd907777fa6193f899cb9a3cb"
ARCH="bca2fe15786a5ddf204f94214dc20454589552ef315e54a102b458e36e467af0"
check(__debug__ and digest(ROOT/"manifest.json")==MARK,"Archive")
MAN=read(ROOT/"manifest.json")
def pinned(p):
    check(digest(p)==MAN["files"][name(p)]["sha256"],name(p))
    return p
sys.path.insert(0,str(G))
pinned(G/"generations.py")
from generations import Store,bind,decode,parts,encode,put
from cuda_profile import profile, require_strict, fingerprint

def registered(k):
    with zipfile.ZipFile(ROOT/"before-online.zip") as z:
        raw=z.read("registered/"+k)
    check(sha(raw)==MAN["code"]["registered/"+k],k)
    return raw.decode("utf-8-sig")

def extract(source,symbols,ns):
    body=[v for v in ast.parse(source).body if isinstance(v,(ast.ClassDef,ast.FunctionDef)) and v.name in symbols]
    check({n.name for n in body}==set(symbols),"Definitions")
    exec(compile(ast.Module(body,[]),"<registered>","exec"),ns)

def engine(cuda):
    check("torch" not in sys.modules,"Process isolation")
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    sys.path[:0]=[str(F),str(R/"E-0102")]
    import torch
    import numpy as np
    torch.set_num_threads(1)
    if cuda:
        check(torch.cuda.is_available(),"CUDA required")
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        require_strict(torch)
        check(profile(torch)==read(pinned(G/"registration.json"))["device"],"CUDA profile")
    import protocol
    from protocol import course
    import objectives as obj
    from runtime import encode as observation,tensors
    from policy_impl import Navigator
    from paired_curriculum import CFG
    from alternatives import PolicyLearner
    ns=dict(torch=torch,random=random,defaultdict=defaultdict,OUT=DATA,read=read,digest=digest,
            course=course,encode=observation,tensors=tensors,WIDTH=16,update=obj.update,
            logps=obj.logps,token_loss=obj.token_loss,SEED=SEED,PolicyLearner=PolicyLearner,
            CFG=CFG,DONORS=protocol.DONORS,HERE=F)
    for path,symbol in ((F/"implementation-extended-v1/protocol.py","Schedule"),
                        (F/"implementation-extended-v1/measure.py","initialize"),(F/"retry_course.py","RetrySchedule")):
        extract(pinned(path).read_text("utf-8-sig"),[symbol],ns)
    extract(registered("night.py"),["collect","training_temperature"],ns)
    extract(registered("pooled_groups.py"),["partition","fit_pooled"],ns)
    for m in list(sys.modules.values()):
        value=getattr(m,"__file__",None)
        if value and Path(value).is_absolute():
            p=Path(value)
            if (p.is_relative_to(R) or p.is_relative_to(D/"maze")) and not p.is_relative_to(I):pinned(p)
    check(digest(F/"objectives.py")==read(N/"registration.json")["code"]["objectives.py"],"Loss")
    pools=read(pinned(F/"train-pools.json"))
    pools.update(read(pinned(F/"family-frontier/train.json")))
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    raw=read(pinned(DATA/"candidates.json"))
    check(sha(pinned(DATA/"registration.json").read_bytes())==raw["registration"] and
          digest(DATA/"candidates.json")==read(pinned(DATA/"training-registration.json"))["source"],"Candidates")
    check(all("train" in r["name"] for r in rows.values()) and len(raw["labels"])==720,"Training scope")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if cuda:torch.cuda.manual_seed_all(SEED)
    return types.SimpleNamespace(torch=torch,course=course,model=Navigator,obj=obj,pools=pools,rows=rows,
        init=ns["initialize"],schedule=ns["RetrySchedule"],collect=ns["collect"],fit=ns["fit_pooled"],
        partition=ns["partition"],temp=ns["training_temperature"])

def config(tag,arm,budget):
    cfg=read(pinned(BR[tag]/str(budget)/"config.json"))
    x=cfg["config"]
    check(cfg["initial"]==x["source_weights"]==MAN["parents"][tag]["archive"]["sha"],"Initial")
    check(x["method"]=="grpo" and x["group"]==4 and x["starts_per_batch"]==16 and x["seed"]==SEED and
          x["budget"]==budget and x["learning_rate"]==.000025 and x["family_bank"]==digest(F/"family-frontier/train.json")
          and x["selection_sha"]==digest(DATA/"decisions/uniform-diagnostic.json") and x["selection_file"]=="uniform-diagnostic.json"
          and cfg["method_implementation"]==digest(F/"objectives.py") and cfg["registration"]==digest(F/"registration.json"),"Config")
    return dict(x,source_weights=MAN["parents"][tag][arm]["sha"])

def thaw(e,raw):
    q=e.schedule(e.pools,SEED)
    check(set(vars(q))==set(raw) and q.keys==raw["keys"] and q.family==raw["family"],"Scheduler")
    for k,v in raw.items():
        if k=="rng":
            for j,state in v.items():q.rng[j].setstate(state)
        elif k=="rng_select":q.rng_select.setstate(v)
        elif k=="weak":q.weak=set(v)
        else:setattr(q,k,v)
    check(fingerprint(normalize(q))==fingerprint(raw),"Queue round-trip")
    return q
