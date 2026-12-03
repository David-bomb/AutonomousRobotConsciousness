import os
from engine import HERE,OLD,base,read,save,sha


if __name__=="__main__":
    inherited=read(OLD/"training-lock.json")
    assert sha(OLD/"training-lock.json")=="f52c8080f749d20b4bdd6f0306ef076eec240ce45a13864cad83ca1fa99a5fb1"
    assert all(sha(base.ROOT/k)==v for k,v in inherited.items())
    paths=[base.ROOT/k for k in inherited]
    paths+=[HERE/k for k in ("engine.py","fit.py","dev.py","check_pilots.py","policy_impl.py","protocol.md","hypothesis.md")]
    target=HERE/"code-lock.json"
    data={os.path.relpath(f,HERE):sha(f) for f in paths}
    if target.exists() and read(target)!=data: raise ValueError("Lock already exists with different sources")
    save(target,data)
