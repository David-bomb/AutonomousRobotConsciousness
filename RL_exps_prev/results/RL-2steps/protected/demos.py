"""Use the shared fresh period-two clean demonstrations for the tree sensor."""
from importlib import import_module
from train import DIPLOM, E16, HERE, STUDY, data, digest, json_write

def register():
    sources=[E16/"sequence/exploration_teacher.py",E16/"sequence/clean_routes.py",
             DIPLOM/"maze/frontier_reserve.py",STUDY/"shared/teacher.py",STUDY/"shared/late_data.py"]
    path=HERE/"demo-protocol.json"
    json_write(path,{
        "main":digest(HERE/"registration.json"),
        "method":"200 fresh period-two demonstration routes. The original partially observed ReserveFrontier chooses actions, the full-map training teacher corrects dangerous moves or stalls, and duplicate detours are removed only when phase, location and memory match and resources dominate.",
        "source":"Use the same deterministic demonstrations as the shared late training stage; if a shared shard has not been built, recompute the matching actions with shared.late_data.clean_actions.",
        "codes":{str(p.relative_to(DIPLOM)):digest(p) for p in sources}})
    return digest(path)

def for_map(row, index, teacher):
    receipt=STUDY/"shared/cache"/f"clean-{(index//10)*10:04d}.json"
    if receipt.exists():
        rec=data.read(receipt)[index%10]
        assert rec["map"]==row["name"]
        return list(map(int,rec["actions"]))
    shared=import_module("results.RL-2steps.shared.late_data")
    return list(map(int,shared.clean_actions(row,teacher)))

