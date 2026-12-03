"""Inspect only the 20 previously registered late diagnostic trajectories."""
import json,zipfile
from banks import DIAG,HERE,bank,save
from common import env,prefix,fields,previous
from collect import phase
def main():
    rows=bank("original");out=[]
    with zipfile.ZipFile(DIAG) as src:
        for name in src.namelist():
            if "late-sequence-data/" not in name:continue
            rec=json.loads(src.read(name))
            if not rec["late"]:continue
            i=rec["index"];base=json.loads(src.read(f"survey/late-opportunity-data/{i:05}.json"))["base"];r=rows[i]
            aa=bytes.fromhex(base["actions"]);e,h=prefix(r,aa[:rec["step"]])
            out.append(dict(index=i,geom=r["geometry"],type=r["family"],tier=r["tier"],details=phase(e),limit=e.limit,until_terminal=len(aa)-e.steps,
                        status=base["outcome"],base=aa[e.steps],teacher=bytes.fromhex(rec["branches"]["finish"]["actions"])[0],
                        teacher_tail=rec["branches"]["finish"]["teacher_steps"],station=rec["branches"]["station"]["teacher_steps"]))
    save(HERE/"original-cases.json",out)
    for z in out:
        p=z["details"]
        print(z["index"],z["type"],p["actual"],p["lattice"],p["stock"],p["sensor"],z["status"],z["until_terminal"],z["station"],flush=True)
if __name__=="__main__":main()
