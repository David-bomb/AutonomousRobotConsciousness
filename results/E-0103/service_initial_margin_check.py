"""Проверка скалярных сдвигов 212. Исходные продолжения те же, что у фазы 193."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import service_initial_consistency as core
from protocol import HERE, course, digest, read

PHASE = 212
FOLDER = "firstmargin49"
ORIGIN = 193
original_inputs = core.inputs


def inputs(n):
    assert n == PHASE
    direct = HERE/FOLDER/"direct/0"
    old = HERE/core.PHASES[ORIGIN]/"direct/0"
    for path in (direct,old):
        assert read(path/"summary.json")["weights"] == digest(path/"weights.pt")
    a=core.policy(direct/"weights.pt","cpu").state_dict()
    b=core.policy(old/"weights.pt","cpu").state_dict()
    assert a.keys() == b.keys() and all(core.torch.equal(v,b[k]) for k,v in a.items())
    return original_inputs(ORIGIN)


def record(path, data):
    assert data["phase"] == PHASE and data["driver"] == digest(Path(core.__file__))
    course.register(path,dict(data,wrapper=digest(Path(__file__)),reference=ORIGIN))


if __name__ == "__main__":
    assert sys.argv[1:] in (["preparation"],["online"])
    with patch.dict(core.PHASES,{PHASE:FOLDER}), patch.object(core,"inputs",inputs), \
            patch.object(core,"course",SimpleNamespace(register=record)):
        core.main(PHASE,sys.argv[1]=="online")
