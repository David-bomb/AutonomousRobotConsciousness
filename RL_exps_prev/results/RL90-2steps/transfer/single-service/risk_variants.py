"""Predefined low-slack deployment restrictions for the calibrated repair scorer."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent

def main():
    base=json.loads((HERE/"pathrank2-latent-r.json").read_bytes())
    for name,slack,late,proof,thresh in (
       ("tight",1,False,False,.75),("guard",2,True,False,.75),("late",8,True,False,.75),
       ("certain",1,False,True,.25),("safe-both",1,False,True,.25)):
        out=dict(base,slack=slack,protect_late=late,only_proven=proof,threshold=thresh)
        if name=="safe-both":out["kinds"]=["F","R"]
        (HERE/("risk-"+name+".json")).write_text(json.dumps(out,separators=(",",":")))
    proof=dict(type="proof",linear=base["coef"],require_proof=True)
    (HERE/"proof-guard.json").write_text(json.dumps(proof,indent=2))
if __name__=="__main__":main()
