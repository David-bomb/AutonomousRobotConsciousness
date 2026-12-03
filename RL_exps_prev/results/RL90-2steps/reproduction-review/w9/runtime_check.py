"""Identify the weights and source modules used by both new policy loaders, without driving a map."""
from pathlib import Path
import sys

from context import RUN as HERE
import measure
from stage import sha, write


def main():
    measure.start("pair")
    origins = {}
    for arm, (load, weights, registration) in measure.policies.items():
        controller = load(weights)
        s = controller.solver
        if controller.previous!=(None,None) or (s.top is not None)!=(arm=="combined"):
            raise ValueError(arm)
        actual = Path(s.first.__file__).resolve().with_name("frozen.pt")
        if actual != measure.LOCAL/"transfer/first-choice/frozen.pt":
            raise ValueError(actual)
        report=dict(first=str(actual),first_sha256=sha(actual),registration=registration,
                    entry=str(Path(sys.modules[load.__module__].__file__).resolve()))
        if arm=="combined":
            prior=Path(s.top.HERE).resolve()/"maps.bin"
            if prior!=measure.LOCAL/"transfer/topology/primary/maps.bin":
                raise ValueError(prior)
            report.update(prior=str(prior),prior_sha256=sha(prior))
        origins[arm]=report
    write(HERE/"runtime-origins.json",origins)


if __name__=="__main__":
    main()
