"""Verify actual SHA identities for both source splits and all three registered banks."""
from itertools import combinations
from collections import Counter
from banks import HERE,SOURCE,lines,save,digest
from data import validate_index
def main():
    table=lines(SOURCE);ex=set((HERE/'exclusions.txt').read_text().split());g=[r['geometry'] for r in table];cohorts={'head-train':{h for i,h in enumerate(g) if not validate_index(i)},'head-validation':{h for i,h in enumerate(g) if validate_index(i)}}
    duplicate=len(g)-len(set(g));pairs={};banks={}
    for name in ('pick','first','second'):
        rows=lines(HERE/(name+'-maps.jsonl'));ids={r['geometry'] for r in rows};assert len(ids)==len(rows)==100 and len(ids&ex)==0;banks[name]={'n':len(ids),'excluded_overlap':len(ids&ex),'sha256':digest(HERE/(name+'-maps.jsonl')),'tiers':dict(Counter(r['tier'] for r in rows))};cohorts[name]=ids
    for x,y in combinations(cohorts,2):pairs[x+' / '+y]=len(cohorts[x]&cohorts[y]);assert not pairs[x+' / '+y]
    save(HERE/'bank-audit.json',dict(source=digest(SOURCE),source_count=len(g),source_duplicate_sha=duplicate,head_train=len(cohorts['head-train']),head_validation=len(cohorts['head-validation']),excluded=len(ex),banks=banks,pairs=pairs,pretraining_overlap='The fixed spatial trunk was originally trained on source rows [0,8000); W9 validation indices [200,300) and [6960,7060) are held only from the new heads. Rows [10000,10800) and each fresh map are outside the spatial trunk training layouts.'));print('source',len(g),'duplicates',duplicate,'pairs',pairs,flush=True)
if __name__=='__main__':main()
