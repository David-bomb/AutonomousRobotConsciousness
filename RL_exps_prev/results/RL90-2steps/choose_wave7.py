"""Freeze the best training-qualified route-field and advantage candidates before fresh validation."""
import argparse

from choose_wave6 import version_totals
from prepare_wave3 import HERE, SURVEY, digest, encode, put

FAMILIES = ("advantage","field")


def shortlist(family):
    fit = version_totals(family,"fit",80)
    if set(fit) != set(range(13)):
        raise ValueError(f"Need thirteen complete physical runs on 80 starts for {family}")
    choices = [i for i in range(1,13) if fit[i]["wins"] >= fit[0]["wins"]-1]
    return [0] + sorted(choices,key=lambda i:(-fit[i]["wins"],i))[:3]


def select():
    winners = []
    selection = {}
    parameters = {}
    files = {}
    for family in FAMILIES:
        choices = shortlist(family)
        fit = version_totals(family,"fit",80)
        pick = version_totals(family,"pick",100)
        assert pick[0]["wins"] == 87
        selection[family] = {i:[fit[i]["wins"],pick[i]["wins"]] for i in choices}
        eligible = [i for i in choices[1:] if pick[i]["wins"] >= pick[0]["wins"]]
        if not eligible:
            continue
        best = max(eligible,key=lambda i:(pick[i]["wins"],fit[i]["wins"],-i))
        winners.append([family,best])
        parameters[family] = pick[best]["parameters"]
        required = ["composed.py","rescue_model.py","directional.py","goal_model.py","goal_data.dll"]
        required.extend(["advantage_update.py","advantage.pt","clone-wave4.pt","vector_policy.py"] if family=="advantage"
                        else ["field_policy.py","route-fields.pt"])
        for name in required:
            files["survey/"+name] = digest(SURVEY/name)
    spec = dict(candidates=winners, parameters=parameters, selection=selection, files=files,
                rule=digest(HERE/"wave7-plan.json"), heldout=digest(HERE/"development-seven/manifest.json"))
    put(HERE/"wave7-candidates.json",encode(spec))
    print(spec["candidates"],selection,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pick-ids",choices=FAMILIES)
    args = parser.parse_args()
    if args.pick_ids:
        print(",".join(map(str,shortlist(args.pick_ids))))
    else:
        select()
