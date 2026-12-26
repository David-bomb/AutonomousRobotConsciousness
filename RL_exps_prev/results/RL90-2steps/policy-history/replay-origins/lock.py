import sys
from common import HERE,RUN,SHARED,SURVEY,DIP,sha,read,write
from controller import CONFIG
from evidence import MODES
FILES=("common.py","draw_api.py","world_draw.dll","history.py","evidence.py","prefixes.cpp","prefixes.dll","controller.py","physical.py","return-head.json","plan.md","decision-plan.md","banks.json")
PARENTS=(SHARED/"core.py",SHARED/"native/world_draw.dll",SURVEY/"origin_witness.cpp",RUN/"survey/paths.bin",RUN/"inpainting/conditioned-layouts/conditioned.dll",
         RUN/"inpainting/conditioned-layouts/worlds.py",RUN/"wave9/first_combined.py",RUN/"wave9/selection.json",RUN/"wave9/seal.json",
         RUN/"transfer/first-choice/frozen.pt",RUN/"geodesics/geodesic-fuel/common.py",RUN/"origin/arrival-arbitration/sources.py",DIP/"maze/environment.py")
def put(name,obj):
    p=HERE/name
    if p.exists():assert read(p)==obj
    else:write(p,obj)
    print(name,sha(p),obj.get("primary"),flush=True)
def main(stage):
    base=dict(files={k:sha(HERE/k) for k in FILES},parents={str(p):sha(p) for p in PARENTS},max_time=6,
              max_origins=64,draw_cap=16,orientations=4,fit=sha(HERE/"fit-terminal.json"),cal=sha(HERE/"cal-terminal.json"))
    if stage=="fit":
        if not (HERE/"draw-audit.json").exists():
            from verify_draw import main as verify_draw
            verify_draw()
        assert read(HERE/"draw-audit.json")["checksum_matches"] and read(HERE/"draw-audit.json")["exact"]==64
        put("pick-lock.json",dict(**base,modes=["wave9"]+[m+"/"+g for m in MODES for g in CONFIG],
             adapter_parity=sha(HERE/"draw-audit.json"),
             criteria="W9 history policy selection: high completed trips, least formerly successful lost, least changed traces, then fixed order"))
    elif stage=="freeze":
        z=read(HERE/"pick-summary.json");modes=z["modes"];pairs=z["pairs"]
        def best(m):
            return min((m+"/"+k for k in CONFIG),key=lambda n:(-modes[n]["outcomes"].get("SUCCESS",0),len(pairs[n+"|wave9"]["losses"]),modes[n]["changed"],list(CONFIG).index(n.split("/")[1])))
        primary=best("policy");gate=primary.split("/")[1];matched=[m+"/"+gate for m in MODES if m!="policy"]
        extras=[best(m) for m in MODES if m!="policy"];diag=[m+"/"+g for m in MODES for g in ("clock","returns-light")]
        put("freeze.json",dict(**base,primary=primary,matched=matched,specific=extras,diagnostic=diag,
                             modes=list(dict.fromkeys(["wave9",primary,*matched,*extras,*diag])),pick=sha(HERE/"pick-summary.json"),prior=sha(HERE/"pick-lock.json")))
    else:raise ValueError(stage)
if __name__=="__main__":main(sys.argv[1])
