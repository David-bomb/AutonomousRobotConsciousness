"""Verify the independent reserve and phase physical fits against archived records."""
from pathlib import Path
from hashlib import sha256
import json
HERE=Path(__file__).resolve().parent
def main():
    train=HERE/"parents/departure";old=HERE.parents[1]/"departure";out={}
    for stage in ("reserve","phase"):
        registered=json.loads((train/(stage+"-episodes.json")).read_bytes())
        original={r["name"]:r for r in map(json.loads,(old/("train-"+stage+".jsonl")).read_bytes().splitlines())}
        episodes=0;steps=0
        for r in registered["ledger"]:
            ref=original[r["name"]]
            assert ref["geometry"]==r["geometry"]
            options={a["index"]:a for a in ref["results"]}
            for trial in r["results"]:
                before=options[trial["index"]]
                assert all(trial[k]==before[k] for k in ("actions","steps","outcome"))
                episodes+=1;steps+=trial["steps"]
        n="train-"+stage+"-weights.json";a=(train/n).read_bytes();assert a==(old/n).read_bytes()
        out[stage]=dict(maps=len(registered["ledger"]),episodes=episodes,total_steps=steps,index=registered["winner"],mode=registered["mode"],
                        metrics=registered["metrics"],sha256=sha256(a).hexdigest())
    (HERE/"parents/departure-comparison.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out)
if __name__=="__main__":main()

