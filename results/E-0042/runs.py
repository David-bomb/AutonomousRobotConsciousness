"""Start only a named registered phase on the accepted T01 or E18-dev scenes."""
import argparse,sys,traceback
from datetime import datetime,timezone
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core42 import *
sys.path.insert(0,str(HERE))
import search42,learn42

def evaluate(out,path,pool,held=False):
    scenes=[c for c,s in panel() if s=="held"] if held else bank(DEV)
    name="held" if held else "dev"
    rows=[]
    with (out/(name+".jsonl")).open("x",encoding="utf-8") as f:
        for record in pool.map(student_episode,[(c,str(path),None) for c in scenes]):
            f.write(json.dumps(record)+"\n");f.flush();rows.append(record)
    by={}
    for fam in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==fam]
        by[fam]=sum(r["success"] for r in rr)
    result=dict(n=len(rows),score=sum(r["success"] for r in rows),families=by,weights=sha(path))
    save(out/(name+"-summary.json"),result);print(out.name,name,result["score"],flush=True)
    return rows

def execute(tag,out,pool):
    save(out/"inputs.json",code_files())
    if tag=="S00":
        path=out/"initial.pt";torch.save(model().state_dict(),path);got=evaluate(out,path,pool)
        assert sha(GREF)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
        original={r["name"]:r for r in lines(GREF)}
        wrong=[r["name"] for r in got if any(r[k]!=original[r["name"]][k] for k in ("moves","status","steps","refuels","repairs"))]
        save(out/"comparison.json",dict(wrong=wrong,reference=sha(GREF)));assert not wrong and len(got)==len(original)==100
    elif tag in ("S01","S02","S03"):search42.run(tag,out,pool)
    elif tag in ("S04P","S04T"):learn42.teach(out,tag=="S04T")
    elif tag in ("S05","S07"):
        path=RUN/("S04T" if tag=="S05" else "S06T")/"frozen.pt"
        evaluate(out,path,pool);free={r["name"]:r for r in evaluate(out,path,pool,True)}
        from forced42 import replay
        teacher={r["name"]:r for r in lines(RUN/"S02/search.jsonl") if r["subset"]=="held" and r["winner"]}
        jobs=[(c,teacher[c["name"]],str(path),free[c["name"]]["moves"]) for c,s in panel()
              if s=="held" and c["name"] in teacher]
        search42.archive(out,"held-cpu-forced.jsonl",jobs,replay,pool)
    elif tag in ("S06P","S06T"):learn42.learn(out,pool,tag=="S06T")

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices="S00 S01 S02 S03 S04P S04T S05 S06P S06T S07".split())
    cli.add_argument("--id");cli.add_argument("--workers",type=int,default=3);args=cli.parse_args()
    out=RUN/(args.id or args.stage);out.mkdir(parents=True,exist_ok=False)
    start=perf_counter();began=datetime.now(timezone.utc).isoformat();ok=False
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:execute(args.stage,out,pool)
        ok=True
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
    finally:
        save(out/"timing.json",dict(stage=args.stage,workers=args.workers,start_utc=began,
             end_utc=datetime.now(timezone.utc).isoformat(),seconds=perf_counter()-start,complete=ok))
