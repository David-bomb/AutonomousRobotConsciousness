"""Archive only complete training runs and their physical actions, never a partial directory."""
from hashlib import sha256
import json
from pathlib import Path
import zipfile

HERE=Path(__file__).resolve().parent
SURVEY=HERE/"survey"
def archive(name,files):
    tmp=HERE/(name+".partial");dst=HERE/name
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(files):
            info=zipfile.ZipInfo(f.relative_to(HERE).as_posix(),(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,f.read_bytes())
    if dst.exists() and sha256(dst.read_bytes()).digest()!=sha256(tmp.read_bytes()).digest():
        raise ValueError(f"Archive would change: {name}")
    tmp.replace(dst)
    return dict(files=len(files),bytes=dst.stat().st_size,sha256=sha256(dst.read_bytes()).hexdigest())

def main():
    groups={}
    versions=[("path-pilot",13),("path-head-phase",13),("mission-path-head-spatial-hard-phase",4)]
    files=[]
    for version,index in versions:
        for split in ("dev","reserve-a","reserve-b"):
            folder=SURVEY/"action-search"/version/split
            paths=list(folder.glob(f"*.{index}.json"));assert len(paths)==100
            files.extend(paths)
    for f in ["wave2-plan.json","wave2-rule.json","wave2-decision.json","prepare_wave2.py","wave2_entry.py"]:
        files.append(HERE/f)
    groups["wave2-selection.zip"]=archive("wave2-selection.zip",files)
    pilot=SURVEY/"terminal-rl/pilot";data=json.loads((pilot/"registration.json").read_bytes())
    files=[pilot/n for n in ["summary.json","registration.json"]]
    for key in data["maps"]:files.extend([pilot/(key+".json"),pilot/(key+".npz")])
    files.extend(SURVEY/f for f in ["episode-actor.json","episode-actor.pt","rollout_actor.py","episode_rl.py"])
    groups["terminal-training-pilot.zip"]=archive("terminal-training-pilot.zip",files)
    (HERE/"stage2-archives.json").write_text(json.dumps(groups,indent=2),encoding="utf8")
    print(groups)
if __name__=="__main__":main()
