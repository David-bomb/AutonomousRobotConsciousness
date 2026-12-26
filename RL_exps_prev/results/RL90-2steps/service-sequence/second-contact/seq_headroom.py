"""Per-geometry upper bound for exactly one intervention at a recorded W9 fork and ordinary continuation."""
from collections import Counter
import json
from seq_banks import HERE,RANGES,EXTRA,put
from seq_audit import good,rank
def run():
    output={};records={}
    for split in (*RANGES,*EXTRA):
        res=Counter();by_phase=Counter();cases=[]
        for f in sorted((HERE/"branches").glob(split+"-*.json")):
            for row in json.loads(f.read_bytes())["maps"]:
                baseline=good(row["baseline_end"]);res["maps"]+=1;res["baseline_reached_long"]+=baseline
                rescue=set();damage=set();full=None;full_options={"short":set(),"long":set(),"any":set()}
                failures={"short":set(),"long":set()};protect=False
                for fork in row["states"]:
                    ph=fork["prior"] or "pre";old=fork["W9"];runs={int(a):z for a,z in fork["actions"].items()};own=runs[old]
                    assert good(own["long"])==baseline
                    for item in runs.values():
                        s=item["next_event"];z=item["long"];kinds={point[1] for point in item["services"]}
                        if fork["prior"] is not None:kinds.add(fork["prior"])
                        res["first_contact_and_terminal_same_step"]+=ph=="pre" and s["kind"] in ("F","R") and not good(s)
                        res["opposite_contact_and_terminal_same_step"]+=len(kinds)==2 and z["kind"] in ("F","R") and not good(z)
                    if any(good(v["long"]) for v in runs.values()) and not baseline:rescue.add(ph)
                    if baseline and any(not good(v["long"]) for v in runs.values()):damage.add(ph)
                    if "archived_full_outcome" in own:
                        current=own["archived_full_outcome"]=="SUCCESS";assert full is None or full==current;full=current
                        if not full and any(v["archived_full_outcome"]=="SUCCESS" for v in runs.values()):full_options["any"].add(fork["step"])
                        for mode in ("short","long"):
                            a=rank(runs,mode,old,None);won=runs[a]["archived_full_outcome"]=="SUCCESS"
                            if won and not full:full_options[mode].add(fork["step"])
                            if full and not won:failures[mode].add(fork["step"])
                res["maps_with_rescuable_long_failure"]+=bool(rescue);res["maps_with_at_least_one_damaging_option"]+=bool(damage)
                if rescue:by_phase[" + ".join(sorted(rescue))]+=1
                if full is not None:
                    res["maps_with_observed_complete_alternatives"]+=1;res["ordinary_full_success"]+=full
                    for k,v in full_options.items():res["full_rescuable_by_"+k]+=bool(v)
                    for k,v in failures.items():res["full_damage_possible_by_"+k]+=bool(v)
                cases.append(dict(name=row["name"],geometry=row["geometry"],ordinary_long=baseline,rescuable_at=sorted(rescue),
                    damaging_at=sorted(damage),ordinary_terminal_success=full,terminal_rescue_forks={k:sorted(v) for k,v in full_options.items()},
                    terminal_damage_forks={k:sorted(v) for k,v in failures.items()}))
        output[split]=dict(counts=res,phase_combinations=by_phase);records[split]=cases
    put(HERE/"single-intervention-headroom.json",dict(splits=output,geometries=records,
        scope="Each geometric map counts once. Perfect hindsight chooses whether and at which one recorded ordinary W9 fork to intervene. After the forced move stock W9 runs unchanged. No unobserved fork or second intervention is counted."))
    print(output,flush=True)
if __name__=="__main__":run()
