"""Воспроизвести аудит. Поздние подтверждения CPU сохранять отдельными неизменяемыми записями."""
from pathlib import Path
from unittest.mock import patch
import service_followup_audit as audit
from service_skills_maps import freeze
from protocol import read, digest, HERE

def append(path,current):
    if not path.exists() or not path.name.startswith("phase-"):
        return freeze(path,current)
    old=read(path)
    if old==current:return
    assert old.keys()==current.keys()
    assert all(v==current[k] for k,v in old.items() if k!="points")
    assert old["points"].keys()==current["points"].keys()
    extra={}
    for k,item in current["points"].items():
        previous=old["points"][k]
        if item==previous:continue
        assert "commands_verified" not in previous and "commands_verified" in item
        assert dict(previous,commands_verified=item["commands_verified"])==item
        p=HERE/k/"dev-native-cpu-replay.json"
        rec=read(p)
        assert rec["commands"]==item["commands_verified"] and rec["weights"]==item["weights"] and rec["all_records_equal"]
        extra[k]=dict(commands=rec["commands"],weights=rec["weights"],replay=digest(p))
    assert extra
    receipt=path.with_name(path.stem+"-late-replays-"+str(len(extra))+".json")
    freeze(receipt,dict(code=digest(Path(__file__)),original=digest(path),replays=extra))
    print("supplement",receipt.name,len(extra),flush=True)

if __name__=="__main__":
    with patch.object(audit,"freeze",append):
        audit.main()
