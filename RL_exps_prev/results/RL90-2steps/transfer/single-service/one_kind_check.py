"""Check every direct-route ceiling in the cell graph and replay every positive witness."""
import json
from shared import HERE,MOVES,Status,make_env,rows
from teacher import Topology
from goal_collect import FuelOnly
from ceiling_check import bfs

def main():
    oracle=json.loads((HERE/"first-service-oracle.json").read_bytes())
    results=[]
    for bank in ("fit","pick"):
        dataset,ledger=rows(bank);maps={r["name"]:r for r in dataset}
        for r in oracle:
            if r["bank"]!=bank:continue
            row=maps[r["name"]];e=make_env(row);k=r["kind"];other="R" if k=="F" else "F"
            for a in ledger[row["geometry"]]["actions"][:r["step"]]:e.step(MOVES[int(a)])
            exact=bfs(e,other)
            assert exact==r["one_kind_optimum"],(r,exact)
            witness=[]
            if exact is not None:
                top=FuelOnly(Topology(e),allowed=k);plan=top.best(e)
                for site in plan:
                    while e.position!=site and e.status is Status.RUNNING:
                        a=top.move(e,site);e.step(MOVES[a]);witness.append(str(a))
                assert e.status is Status.SUCCESS and len(witness)==exact
                assert (e.repairs if k=="F" else e.refuels)==0
            results.append(dict(bank=bank,name=r["name"],geometry=row["geometry"],first=k,step=r["step"],
                                baseline=r["status"],cell_optimum=exact,physical_witness="".join(witness)))
    (HERE/"one-kind-check.json").write_text(json.dumps(results,separators=(",",":")))
    print("single-type cell graph",len(results),"physical wins",sum(r["cell_optimum"] is not None for r in results),flush=True)
if __name__=="__main__":main()
