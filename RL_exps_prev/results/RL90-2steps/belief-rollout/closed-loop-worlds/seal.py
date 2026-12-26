"""Seal callable runtime modules, canonical stationary parent and empirical path bank."""
import json,os
from pathlib import Path
from publish import P,DIP,DST,sha,write,provenance
def seal():
    provenance();refs=json.loads((P/'runtime-provenance.json').read_bytes())['files']
    files={Path(os.path.relpath((DIP/name).resolve(),DST)).as_posix():h for name,h in refs.items()}
    for rel in ('belief_rollout_entry.py','ordinary.py','core.py','h24-selection.json','native/world_draw.dll','native/paths.bin'):
        files[rel]=sha(P/rel)
    write(P/'seal.json',dict(entry='belief_rollout_entry.py',loader='load',weights='h24-selection.json',output='scores(Observation) -> eight numbers in enum Move order',reset='load fresh bytes at every new map; two preceding real F/R readings initialized to None',pythonpath=['.'],files=files,prospective=sha(P/'prospective-freeze.json'),primary=sha(P/'rule.json'),eq=sha(P/'equal-threshold-freeze.json'),smoke=sha(P/'smoke-observations.json')))
    print('sealed',sha(P/'seal.json'),len(files))
if __name__=='__main__':seal()
