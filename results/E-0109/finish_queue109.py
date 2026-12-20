"""One checked sequence of the remaining E-0109 jobs. Run only from the laboratory root."""
from pathlib import Path
import sys,subprocess,time,json
K=Path(__file__).resolve().parent
def run(script,*args):
    print("Queue",script,*args,flush=True)
    subprocess.run([sys.executable,"-B","-u","-X","utf8",str(K/(script+".py")),*args],check=True)
def require(p):
    if not p.is_file():raise RuntimeError(str(p))
    return json.loads(p.read_bytes())
def closed(label):return K/"runs"/label/"closed.json"
if __name__=="__main__":
    require(closed("L13-new"))
    for tag in ("L14","L15","L05","L08","L10","L11","L16"):
        labels=[tag+"-"+a for a in ("old","new")]
        remaining=[z for z in labels if not closed(z).is_file()]
        if remaining:run("online109",*remaining)
        for label in labels:require(closed(label))
    require(closed("S38-hist"))
    for arm in ("old","new"):
        if not (K/"native"/arm/"result.json").is_file():run("inventory109",arm)
        if not (K/"side"/arm/"result.json").is_file():run("side109",arm,"5")
        run("s38_gate109",arm)
        if not closed("S38-"+arm).is_file():run("offline109","S38-"+arm)
        require(closed("S38-"+arm))
    for arm in ("old","new"):
        if not (K/"additional"/arm/"sampling.json").is_file():run("additional109",arm)
    print("Finished paired replays and input checks.",flush=True)
