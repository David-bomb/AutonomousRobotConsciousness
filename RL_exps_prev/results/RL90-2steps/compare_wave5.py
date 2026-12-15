"""Apply all six held-out training hundreds and common dev to the frozen candidates."""
import json
from prepare_wave3 import HERE,digest,encode,put
from choose_wave5 import read


def main():
    reg=json.loads((HERE/"wave5-candidates.json").read_bytes())
    for n,h in reg["source_hashes"].items():assert digest(HERE/n)==h,n
    prior=json.loads((HERE/"wave4-decision.json").read_bytes())["totals"]
    blocks=["dev","A","B","C","D","E","F"]
    base=[prior[k] for k in blocks[:5]]+[read("reserve-"+k.lower(),100,7)[0] for k in blocks[5:]]
    stats={};qualified=[]
    for identifier in reg["candidates"]:
        numbers=[read("dev" if k=="dev" else "reserve-"+k.lower(),100,identifier)[0] for k in blocks]
        stats[str(identifier)]=numbers
        def groups(x):return [x[0],sum(x[1:3]),sum(x[3:5]),sum(x[5:7])]
        diff=[a-b for a,b in zip(groups(numbers),groups(base))]
        if min(diff)>=0 and max(diff[:3])>0:
            qualified.append((sum(numbers[5:7]),numbers[0],sum(numbers[1:5]),-identifier,identifier))
    winner=max(qualified)[-1] if qualified else None
    report=dict(registration=digest(HERE/"wave5-candidates.json"),blocks=blocks,wave4=base,candidates=stats,promoted=winner)
    put(HERE/"wave5-decision.json",encode(report));print(report)


if __name__=="__main__":main()
