"""Fix common training exposure solely from timestamped completed file names, without reading outcomes."""
from datetime import datetime,timezone
from pathlib import Path
import json,time
HERE=Path(__file__).resolve().parent
CUTOFF=datetime(2026,11,28,11,15,tzinfo=timezone.utc).timestamp()
def counts(s,shards):
    folder=HERE/'branches';out={}
    for j in shards:
        files=[folder/f'{s}-{j:03}-{i:03}.json' for i in range(100)]
        out[j]=sum(f.exists() and f.stat().st_mtime<=CUTOFF for f in files)
    return out
def main():
    path=HERE/'physical-budget-v2.json';ext=[19+6*j for j in range(24)]
    while not path.exists():
        now=time.time();fe=counts('extension',ext);va=counts('val',range(8))
        if now<CUTOFF and not (sum(fe.values())==2400 and sum(va.values())==800):
            time.sleep(min(15,max(.5,CUTOFF-now)));continue
        n=max(k for k in range(0,25,4) if all(fe[j]==100 for j in ext[:k]))
        v=max(k for k in (4,8) if all(va[j]==100 for j in range(k)))
        orig=max(k for k in (0,12,24) if all(fe[j]==100 for j in ext[:k]))
        result=dict(cutoff='2026-11-28T11:15:00Z',recorded=datetime.now(timezone.utc).isoformat(),extension_shards=ext[:n],validation_shards=list(range(v)),core_fit=1600,student_source=200,counts_by_extension_shard=fe,counts_by_validation_shard=va,original_rule_would_select=ext[:orig],rule_document='cohort-amendment-20261128T104608Z.json',evidence='File names and modification times only. Every member of each complete group had all 100 preassigned cases written no later than cutoff.')
        tmp=HERE/'budget-v2.prepared';tmp.write_text(json.dumps(result,separators=(',',':')),encoding='ascii');tmp.replace(path)
    print(path.read_text(),flush=True)
if __name__=='__main__':main()
