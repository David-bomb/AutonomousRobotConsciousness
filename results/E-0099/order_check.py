"""Проверка чувствительности контроля 80 и расширения 200 к порядку карт."""
from pathlib import Path
from unittest.mock import patch

from run import (BASE, CONFIG, HERE, NAME, RewardRide, checked_save, digest, evaluate,
                 event, learning, prepare, save, torch, trainer)


def main():
    train,prior,sets=prepare()
    root=HERE/"order-check"
    seed=trainer.SEED+2+20
    plan=dict(sizes=[80,200],original_deck_seed=seed+3,alternate_deck_seed=seed+4,
              start=digest(BASE/"state.pt.gz"),parent=digest(HERE/"registration.json"),
              source=digest(Path(__file__)),budget=trainer.BUDGET,
              primary="fresh100",change="only shuffled training-map deck seed changes at initialization")
    checked_save(root/"plan.json",plan)
    event("C99-ORDER-PLAN","После результата на 200 зарегистрирован парный контроль 80/200 с другим seed порядка карт и общим исходным снимком.",root/"plan.json")
    results={}
    for n in plan["sizes"]:
        arm=f"uniform-{n}"
        folder=root/arm
        learner=learning.Learner(CONFIG.copy())
        assert next(learner.net.parameters()).is_cuda
        trainer.restore(BASE/"state.pt.gz",learner)
        learner.net.train()
        with patch.multiple(trainer,OpenRide=RewardRide,event=event):
            trainer.train(learner,train[:n],prior,2,4,folder,NAME,"C99-ORDER-"+arm)
        results[arm]=evaluate(learner.net,sets,folder/"frozen")
        event("C99-ORDER-"+arm+"-V","Завершён повтор при изменённом порядке карт.",folder/"frozen/summary.json")
        print(arm,[(key,row["finishes"]) for key,row in results[arm].items()],flush=True)
    save(root/"result.json",results)


if __name__=="__main__":
    main()
