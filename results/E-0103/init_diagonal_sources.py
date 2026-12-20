"""Подготовить регистрацию модели на уровне источника, где её читает diagonal_projection.prepare."""
from pathlib import Path
from diagonal_restricted import OUT, SOURCES, STEPS, donor
from protocol import HERE,course,digest,read


def main():
    if (HERE/"verified-target.json").exists():return
    common=digest(OUT/"registration.json")
    assert read(OUT/"check.json")["registration"]==common
    assert digest(HERE/"diagonal_restricted.py")==read(OUT/"registration.json")["driver"]
    reports={}
    for k,parent in SOURCES.items():
        if k=="old":continue
        sha=digest(parent/"weights.pt")
        assert sha==read(OUT/"registration.json")["weights"][k]
        info=dict(common=common,source=k,weights=sha)
        root=OUT/k
        assert donor(k)==root/"four"/str(STEPS)
        course.register(root/"four/registration.json",info)
        course.register(root/"registration.json",info)
        assert digest(root/"registration.json")==digest(root/"four/registration.json")
        cfg=donor(k)/"config.json"
        if cfg.exists():assert read(cfg)["registration"]==digest(root/"registration.json")
        reports[k]=digest(root/"registration.json")
    course.register(OUT/"initialization.json",dict(code=digest(Path(__file__)),common=common,sources=reports,
        issue="First start stopped before first update. The trainer reads source/registration.json while phase 88 writes source/four/registration.json. This prerequisite registers the identical source binding at both paths without changing any registered code, schedule, optimizer or weights."))
    print("Verified source registrations:",reports,flush=True)


if __name__=="__main__":main()
