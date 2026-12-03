"""Compare ordinary route evidence at the actual last viable diagnostic opening with its teacher endpoint."""
import json,zipfile
from banks import HERE,DIAG,bank,save
from common import prefix,advance,clone
from route_policy import board,action,MENU
def main():
    rows=bank("original");out=[]
    with zipfile.ZipFile(DIAG) as src:
        for file in src.namelist():
            if "late-sequence-data/" not in file:continue
            z=json.loads(src.read(file))
            if not z["late"]:continue
            i=z["index"];r=rows[i];b=json.loads(src.read(f"survey/late-opportunity-data/{i:05}.json"))["base"]
            t=z["step"];aa=bytes.fromhex(b["actions"]);e,h=prefix(r,aa[:t]);v=e.view;truth=z["branches"]["station"]
            moves=bytes.fromhex(truth["actions"])[:truth["teacher_steps"]];q=clone(e)
            for a in moves:advance(q,a)
            dest=q.level.grid[q.position[1]][q.position[0]]
            x,info,mask=board(v,h);parent=aa[t];teach=moves[0]
            preds={k:action(v,h,parent,c) for k,c in MENU.items()}
            out.append(dict(index=i,geometry=r["geometry"],stock=[v.fuel,v.health],sensors=[v.fuel_distance,v.repair_distance],known=info.tolist(),
                      target=dest,teacher_distance=len(moves),parent=parent,teacher=teach,preds=preds,x=x.tolist(),legal=mask.tolist()))
            print(i,dest,len(moves),parent,teach,preds["joint"],list(map(int,info[:4])),round(info[4],2),flush=True)
    save(HERE/"opening-evidence.json",out)
if __name__=="__main__":main()
