"""Полный подсчёт различающих возвратов в записанных Q01p/Q01. Без запуска среды."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
result={}
for stage in ("Q01p","Q01"):
    count=Counter()
    for path in (root/"runs"/stage).glob("case-*.json"):
        for state in json.loads(path.read_bytes())["states"]:
            count["states"]+=1
            by=defaultdict(dict)
            for b in state["branches"]:
                by[b["continuation"]][b["action"]]=b["status"]=="SUCCESS"
            informative=False
            for values in by.values():
                for x,y in combinations(values.values(),2):
                    count["pairs_with_fixed_continuation"]+=1
                    count["pairs_disagree_success"]+=int(x!=y)
                    informative|=(x!=y)
            count["states_with_contrast"]+=int(informative)
    result[stage]=dict(count)
print(json.dumps(result,indent=2))
(root/"evaluation/return-contrast.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

