"""Снять три первых зарегистрированных бюджета курса обязательных сервисных объездов."""
from pathlib import Path
from unittest.mock import patch

import night
import service_goal_course as study
from protocol import HERE, course, digest

OUT = study.OUT


class FirstBudgetFinished(Exception):
    pass


def register():
    spec = study.register()
    course.register(OUT/"first-budget-registration.json", dict(
        driver=digest(Path(__file__)), study=digest(OUT/"training-registration.json"),
        arms=study.ARMS, budget=spec["budgets"][0],
        rule="Run the existing scientific driver through the first complete checkpoint of all three warm arms. Subsequent invocations reuse full optimizer, sampler and RNG."))
    return spec


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"first-budget.json").exists():
        return
    spec = register()
    run = night.run
    points = {}
    def first(cfg, *args, **kwargs):
        if cfg["budget"] > spec["budgets"][0]:
            raise FirstBudgetFinished
        result = run(cfg, *args, **kwargs)
        folder = HERE/"runs"/night.key(cfg)/str(cfg["budget"])
        points[cfg["course"]] = dict(folder=folder.relative_to(HERE).as_posix(), dev=result["dev"],
                                     stage=result["stage"], commands=result["commands"],
                                     weights=result["weights"], receipt=digest(folder/"summary.json"))
        return result
    with patch.object(night, "run", first):
        try:
            study.main()
        except FirstBudgetFinished:
            pass
    if (HERE/"verified-target.json").exists():
        return
    assert set(points) == {"service-reached-"+a for a in study.ARMS}
    course.register(OUT/"first-budget.json", dict(registration=digest(OUT/"first-budget-registration.json"), points=points))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--register"]:
        register()
    else:
        main()
