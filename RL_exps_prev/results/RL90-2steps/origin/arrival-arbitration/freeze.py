from pathlib import Path
import json
from banks import HERE,RUN,sha,write
from controller import HOW,SIMPLE,LEARNED

def main():
    pick=json.loads((HERE/"pick/summary.json").read_bytes())["results"]
    def rank(k):
        z=pick[k]
        return (-z["outcomes"].get("SUCCESS",0),len(z["losses"]),len(z["different"]),z["overrides"],HOW.index(k))
    simple=min(SIMPLE,key=rank)
    learned=min(LEARNED,key=rank)
    name=min((simple,learned),key=rank)
    model=json.loads((HERE/"model.json").read_bytes())
    write(HERE/"weights.json",dict(model=model,mode=name))
    files=["weights.json","controller.py","features.py","sources.py","origin.py","banks.py",
           "model.json","feature-schema.json","banks.json","hold-1.jsonl","hold-2.jsonl"]
    expected={"wave9":"a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca",
              "wave6":"716d7681cf56f17d09a95040a70a5ab722061b16c58694127d721501d26b344f",
              "margins/arrival-margin":"b04e7fa33ffb1a24657728d2a1f92d8179509c18cd9c13acc24ca283e19d7f28"}
    assert all(sha(RUN/d/"seal.json")==digest for d,digest in expected.items())
    write(HERE/"freeze.json",dict(winner=name,simple=simple,learned=learned,files={f:sha(HERE/f) for f in files},parents=expected,
          pick={k:list(rank(k)) for k in HOW},method="most complete successes, fewest lost wave9 successes, fewer changed routes, fewer overrides, preregistered order"))
    print("Frozen",name,simple,learned,flush=True)

if __name__=="__main__":
    main()
