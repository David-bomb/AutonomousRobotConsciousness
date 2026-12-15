"""Независимый dev-повтор выбранного P или PH. Вход — зафиксированный реестр весов и кода."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time


ROOT=Path("C:/Users/David/University/Diplom")
RESULTS=ROOT/"results"
PHYSICS={"environment":"1c735a6ea91ef7bbcf68f17487974c42a35dc06f2fd53b2a7899bf344712372b",
         "levels":"6b100178a475715d90399ca3aa9cf32530981d94af2ceaa0b6467bb6a247a842",
         "interface":"71009a026fe9825b31c66f416bd0ae7e8fa21f780d08e42ac5b1ab3d7aab662f",
         "memory":"026f40914da9f29b687b181884c11dcd1ba521a8b8aa06b4292e90f1bdb67b57",
         "grid":"e0e0e0a3bc7912a2d08f68210d980cafe78aa810bd7a68bc9d57461d9661d867"}
BRANCH={"P06":"E-0039","PH06":"E-0040"}
ENGINE_SHA="817b72fed5bc1e6415cec4aaa28828556f9bb8069d29e7becbb1024b4cf6b862"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(name):
    branch=RESULTS/BRANCH[name]
    out=branch/"evaluation"/name
    pins=out.parent/(name+"-pins.json")
    archive=json.loads(pins.read_bytes())
    engine=RESULTS/"E-0022/evaluation/repeat.py"
    assert digest(engine)==ENGINE_SHA and digest(Path(__file__))==archive["runner_sha256"]
    assert all(digest(ROOT/"maze"/(p+".py"))==h for p,h in PHYSICS.items())
    assert archive["run"]==name and archive["selected_weights_sha256"]==digest(branch/archive["weights"])
    assert archive["reference_sha256"]==digest(branch/archive["reference"])
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.path.insert(0,str(engine.parent))
    import repeat
    repeat.BRANCH[name]=BRANCH[name]
    out.mkdir(exist_ok=False)
    repeat.save(out/"started.json",dict(run=name,utc_epoch=time.time(),pins_sha256=digest(pins)))
    try:
        repeat.replay(name,out)
        raw=(out/"outcomes.jsonl").read_bytes()
        observed=[json.loads(line) for line in raw.splitlines()]
        original={r["name"]:r for r in map(json.loads,(branch/archive["reference"]).read_bytes().splitlines())}
        assert len(observed)==len(original)==100
        fields=("moves","status","steps","refuels","repairs")
        # Отдельная явная проверка не допускает случайного пропуска отсутствующего поля.
        matches={k:sum(r[k]==original[r["name"]][k] for r in observed) for k in fields}
        repeat.save(out/"service-and-commands.json",dict(matches=matches,commands=sum(r["steps"] for r in observed),
                    refuels=sum(r["refuels"] for r in observed),repairs=sum(r["repairs"] for r in observed),
                    outcome_sha256=sha256(raw).hexdigest()))
        assert min(matches.values())==100,matches
    except BaseException as exc:
        repeat.save(out/"failed.json",dict(error=repr(exc)))
        raise


if __name__=="__main__":
    run(sys.argv[1])
