from common import HERE,RUN,SURVEY,read,write,sha
from pathlib import Path
def main():
    files="plan.md registration.json analogues.cpp analogues.dll build.cmd analogs.py common.py banks.py observe.py controller.py measure.py banks.json training.json".split()
    parents=[*(SURVEY/k for k in ("walk_grammar.py","walk_grammar.dll","walk-grammar-rank.npz","walk-turns.bin","fuel_walk_policy.py","fuel_walks.dll","fuel_gate.py")),
             RUN/"wave9/seal.json",RUN/"origin/arrival-arbitration/sources.py",RUN/"geodesics/geodesic-fuel/common.py"]
    doc=dict(files={k:sha(HERE/k) for k in files},parents={str(p.relative_to(RUN)):sha(p) for p in parents},
             indices={k:read(HERE/k)["sha"] for k in ("pilot-build.json","index-build.json")})
    out=HERE/"core-freeze.json"
    if out.exists():assert read(out)==doc
    else:
        assert not list(HERE.glob("predictions-*")) and not (HERE/"choice.json").exists()
        write(out,doc)
    print("core",sha(out),flush=True)
if __name__=="__main__":main()
