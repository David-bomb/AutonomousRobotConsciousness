"""Проверка сохранения навыков обеими конечными политиками на общих полях."""
from compare import HERE, SEED, Learner, digest, evaluate, event, lines, read, save, torch


def main():
    pair = read(HERE/"result.json")
    bank = lines(HERE/"stage.jsonl")
    reg = HERE/"final-fields-registration.json"
    contract = dict(purpose="retention and transfer; no decisions or training",
                    stage_sha256=digest(HERE/"stage.jsonl"),seed=SEED,
                    weights={arm:digest(HERE/result["final_weights"]) for arm,result in pair.items()})
    if reg.exists():
        assert read(reg) == contract
    save(reg,contract)
    event("C96-FIELDS","Диагностика после обучения. Сравнить конечные веса на всех 48 этапных картах, использовать сохранённые поездки при совпадении весов и карт.",reg)
    results={}
    for arm,result in pair.items():
        learner = Learner(dict(method="sarsa",lr=.0003,batch=48,epsilon=[.5,.1]))
        weights = HERE/result["final_weights"]
        learner.net.load_state_dict(torch.load(weights,weights_only=True,map_location="cuda")["state"])
        last=result["stages"][-1]
        for tier in range(1,4):
            selection=[r for r in bank if r["tier"]==tier]
            label=f"C96-{arm}-FINAL-P{tier}"
            if tier == last["tier"]:
                folder = weights.parent/"stage"
                assert set(read(folder/"registered.json")["maps"])=={r["name"] for r in selection}
                stats = read(folder/"result.json")
                event(label,"Использованы 16 сохранённых поездок этих весов на тех же картах.",folder/"result.json")
            else:
                folder=HERE/arm/"final-fields"/f"p{tier}"
                stats=evaluate(learner,selection,arm,folder,label)
            results.setdefault(arm,[]).append(dict(tier=tier,finishes=stats["successes"],
                qualified=stats["qualified"],rides=(folder/"rides.json").relative_to(HERE).as_posix()))
    save(HERE/"final-fields.json",results)
    print(results,flush=True)


if __name__=="__main__":
    main()
