"""Сопоставить удержанную номинацию и номинацию по dev на одних подготовительных снимках."""
from pathlib import Path
from achieved_diversity_training import OUT as BANK, ARMS, ONLINE
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read

OUT=HERE/"diversity-nomination-comparison"


def register():
    roster=read(BANK/"nominations.json")
    choices={}
    for arm in ARMS:
        members=[p for p in roster["points"] if p["arm"]==arm]
        held=roster["nominees"][arm]
        direct=max(members,key=lambda p:(p["dev"],p["stage"],-p["step"]))
        assert len(members)==4 and all(p["weights"]==digest(BANK/arm/"models/warm"/str(p["step"])/"weights.pt") for p in members)
        choices[arm]=dict(held=held,dev=direct)
    spec=dict(code=digest(Path(__file__)),preparation=digest(BANK/"training-registration.json"),
              registry=digest(BANK/"nominations.json"),choices=choices,transfer=digest(HERE/"own_grpo_transfer.py"),
              seed=SEED,device="cuda",online=ONLINE,
              design="For both achieved-goal diversity treatments keep the published native40/d32/d16 nomination and its complete GRPO transfer. As a separate development-selected comparison freeze the preparatory checkpoint with most true dev finishes, breaking ties by stage then lower budget. Rank only the already completed four preparation points per arm. Give each distinct alternative the same transfers with uniform retry, G4 x 16 starts, T=.25 and fresh Adam .000025. Report the two selection criteria and the actual paired online differences at all budgets. Development is explicitly reused for candidate selection; personal test and final validation are closed. If the dev-nominated branch exceeds 34 and the matched held-nominated point, repeat the strongest such pair on seed+1 through that budget.")
    course.register(OUT/"registration.json",spec)
    return spec


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    reference=read(BANK/"complete.json")["outcomes"]
    result={}
    hits=[]
    for arm,pair in spec["choices"].items():
        archive=reference[arm]
        held=pair["held"]
        alternate=pair["dev"]
        if alternate["weights"]==held["weights"]:
            current=archive
        else:
            current=transfer("goal-count-dev-"+arm,BANK/arm/"models/warm"/str(alternate["step"]),ONLINE)
        if (HERE/"verified-target.json").exists(): return
        assert [p["budget"] for p in archive]==[p["budget"] for p in current]==list(ONLINE)
        compared=[]
        for old,new in zip(archive,current,strict=True):
            reviewed=dict(budget=new["budget"],held_dev=old["dev"],dev_selected_dev=new["dev"],delta=new["dev"]-old["dev"],
                          held_stage=old["stage"],dev_selected_stage=new["stage"],held_weights=old["weights"],dev_weights=new["weights"])
            compared.append(reviewed)
            if new["dev"]>34 and reviewed["delta"]>0: hits.append((arm,reviewed))
        result[arm]=dict(alternative=current,paired=compared)
    if hits:
        a,p=max(hits,key=lambda v:(v[1]["dev_selected_dev"],v[1]["delta"],v[1]["dev_selected_stage"],-v[1]["budget"]))
        budgets=[b for b in ONLINE if b<=p["budget"]]
        for kind,n in spec["choices"][a].items():
            result["repeat-"+kind]=transfer("goal-count-"+kind+"-replicate-"+a,BANK/a/"models/warm"/str(n["step"]),budgets,SEED+1)
            if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=result))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    else: main()
