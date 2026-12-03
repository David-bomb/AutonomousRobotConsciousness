from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent;chosen={'candidate':'jointPlan','data':'original 96 maps, no sequence/dev consulted','files':{q:hashlib.sha256((p/q).read_bytes()).hexdigest() for q in ['topology.py','common.py','joint.dll','maps.bin','fitted96/bank.json','fitted96/summary.json']},'success':80,'base':78,'rescued':4,'lost':2,'next':'sequence offset 0 of 100, second block offset 25 of 100, separately disjoint from 8000 fit and original'};(p/'original-nomination.json').write_text(json.dumps(chosen,indent=2),encoding='utf8')
