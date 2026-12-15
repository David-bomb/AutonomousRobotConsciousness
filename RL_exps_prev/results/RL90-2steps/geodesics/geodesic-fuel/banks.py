from pathlib import Path
import importlib,json,os
from common import HERE,DIP,RUN,sha,write

SEEDS={'pick':891133703,'hold-1':891133701,'hold-2':891133702}
def register():
    own=HERE/'excluded-geometry.txt';counts={};sources={}
    if own.exists():
        assert sha(own)=='b1aa021ebc63885e70db4872f740b95150acc91c031d8c5c6d7a926764f1b250'
        all_geom=set(own.read_text(encoding='utf8').split())
    else:
        projects=HERE.parents[1];all_geom=set()
        def add(label,path,plain=False):
            with path.open('r',encoding='utf8') as stream:
                # Other research banks are provided strictly as geometry fingerprints.
                geom={line.strip() if plain else json.loads(line)['geometry'] for line in stream}
            assert all(len(x)==64 and set(x)<=set('0123456789abcdef') for x in geom)
            counts[label]=dict(geometries=len(geom),already=len(geom&all_geom));sources[label]=sha(path);all_geom.update(geom)
        family=projects/'diplom-rl90-directions/family-fuel';add('director-family',family/'exclusions.txt',True)
        for f in ('first-maps.jsonl','second-maps.jsonl','pick-maps.jsonl'):add('family-'+f,family/f)
        for f in ('hold-1-maps.jsonl','hold-2-maps.jsonl','pick-maps.jsonl'):add('contact-'+f,projects/'diplom-rl90-contact/contact-values'/f)
        for directory in ('landmark-router-hold','fuel-gradient-hold','walk-grammar-hold','transfer-banks-36'):
            for p in sorted((projects/'diplom-rl90'/directory).glob('block-*.jsonl')):add(directory+'/'+p.name,p)
        budget=RUN/'resource/budget-returns';add('own-prior-list',budget/'excluded-before-budget.txt',True)
        for f in ('hold-1.jsonl','hold-2.jsonl'):add('budget-'+f,budget/f)
        for rel in ('data/train.jsonl','sequence/train.jsonl','sequence/spatial/large.jsonl'):add('E16-'+rel,DIP/'results/E-0016'/rel)
        own.write_bytes(('\n'.join(sorted(all_geom))+'\n').encode());write(HERE/'exclusion-sources.json',dict(counts=counts,checksums=sources,union=len(all_geom),sha=sha(own)))
    gen=importlib.import_module('results.ARC-dot.source.ARC-stress-100.make_hard_maps');prior=set(all_geom);manifest={}
    for stage,seed in SEEDS.items():
        gen.SEED=seed;batch=list(gen.generate(prior));g={r['geometry'] for r in batch};assert len(g)==100 and not g&prior
        for r in batch:r['name']='geodesic-'+str(seed)+'-'+r['name']
        prior.update(g);path=HERE/(stage+'.jsonl');blob=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in batch).encode()
        if path.exists():assert path.read_bytes()==blob
        else:path.write_bytes(blob)
        manifest[stage]=dict(seed=seed,sha=sha(path),geometries=sorted(g),tiers={t:sum(r['tier']==t for r in batch) for t in ('H1','H2','H3','H4')})
    write(HERE/'banks.json',dict(exclusions=len(all_geom),excluded_sha=sha(own),generator_sha=sha(Path(gen.__file__)),banks=manifest))
    print('banks',len(all_geom),{k:v['sha'] for k,v in manifest.items()},flush=True)
if __name__=='__main__':register()
