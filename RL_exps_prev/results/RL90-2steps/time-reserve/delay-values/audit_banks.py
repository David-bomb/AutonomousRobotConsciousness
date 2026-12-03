"""Canonical generator fingerprints, complete disjointness and exact prospective regeneration."""
from banks_delay import HERE,SOURCE,SEEDS,generator,lines,make,digest,save
def main():
    g=generator();prior=set((HERE/'excluded.txt').read_text().split());exclude=set(prior);seen=set();banks={}
    for bank,seed in SEEDS.items():
        p=HERE/(bank+'-maps.jsonl');rows=lines(p);assert rows==make(g,seed,exclude);ids={r['geometry'] for r in rows};assert not ids&seen and not ids&prior;seen.update(ids)
        assert all(g.geometry(r['grid'])==r['geometry'] for r in rows);banks[bank]=dict(count=len(rows),sha256=digest(p),exact_regeneration=True)
    train=[];valid=[];extra=[]
    for group,paths in ((train,sorted((HERE/'fresh').glob('train-*.jsonl'))),(valid,sorted((HERE/'fresh').glob('valid-*.jsonl'))),(extra,sorted((HERE/'extra').glob('*.jsonl')))):
        for p in paths:
            rows=lines(p)
            for r in rows:
                key=g.geometry(r['grid']);assert key==r['geometry'] and key not in seen and key not in prior;seen.add(key);group.append(key)
    save(HERE/'bank-audit.json',dict(previous_exclusions=len(prior),new_unique=len(seen),five_prospective_banks=banks,fresh_training=len(train),fresh_validation=len(valid),extra_proposal_training=len(extra),intersections_with_previous=0,mutual_intersections=0,all_canonical_grid_digests_checked=True,original_source_sha256=digest(SOURCE)))
if __name__=='__main__':main()
