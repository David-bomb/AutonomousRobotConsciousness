"""Завершить первый зарегистрированный бюджет трёх новых сравнений одним процессом CUDA."""
from pathlib import Path
from unittest.mock import patch

import achieved34_rollout_pool as sizes
import achieved_continuation as continuation
import long_achieved_course as distance
import night
from protocol import HERE, SEED, course, digest, read

OUT=HERE/"early-budgets"


class NextBudget(Exception):
    pass


def register():
    spec=dict(driver=digest(Path(__file__)),rules=[digest(p) for p in (continuation.OUT/"registration.json",
              sizes.OUT/"registration.json",distance.OUT/"training-registration.json")],
              design="Advance three independently preregistered experiments to their first complete budget before extending any of them. Order: exact online34 continuation and two rates at cumulative 131072, six new rollout allocations to 32768, three reached-distance curricula to 16384. One CUDA optimizer at a time. All measured groups, checkpoints and physical tapes are the ordinary production ones in the original branch directories. When the original drivers resume, cached earlier points and their own Adam/RNG/schedule carry forward. No modifications to losses, sampling, evaluation or budgets.")
    course.register(OUT/"registration.json",spec)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    assert (HERE/"leader-family/complete.json").exists()
    register()
    run=night.run
    points={}
    for name,driver in (("continuation",continuation.main),("rollout",sizes.main),("distance",distance.main)):
        marker=OUT/(name+".json")
        if marker.exists():
            points[name]=read(marker)
            continue
        observed={}
        def limited(cfg,*args,**kwargs):
            if name=="continuation":
                limit=131072 if cfg["origin"]=="own-achieved-more" else 131072-65550
            else:
                limit=32768 if name=="rollout" else 16384
            if cfg["budget"]>limit: raise NextBudget
            r=run(cfg,*args,**kwargs)
            file=HERE/"runs"/night.key(cfg)/str(cfg["budget"])/"summary.json"
            observed[file.relative_to(HERE).as_posix()]=dict(dev=r["dev"],stage=r["stage"],commands=r["commands"],
                                                          weights=r["weights"],receipt=digest(file))
            return r
        with patch.object(night,"run",limited):
            try: driver()
            except NextBudget: pass
        if (HERE/"verified-target.json").exists(): return
        expected={"continuation":3,"rollout":6,"distance":3}[name]
        if name=="rollout" and not read(sizes.OUT/"calibration-result.json")["eligible"]: expected=0
        assert len(observed)==expected
        course.register(marker,observed)
        points[name]=observed
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),points=points))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    else: main()
