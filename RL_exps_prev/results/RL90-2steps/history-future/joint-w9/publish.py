"""Verify fixed parent dependencies and mirror exactly this study's own deliverables in Diplom."""
import argparse,json,os,shutil
from pathlib import Path
from banks import P,DIP,write,sha
RUN=DIP/'results/RL90-2steps';DEST=RUN/'history-future/joint-w9'
def read(p):return json.loads(p.read_bytes())
def seal():
    deps={}
    def add(f,digest=None):
        f=f.resolve();assert f.is_relative_to(DIP.resolve())
        actual=sha(f);assert digest is None or actual==digest,(f,digest,actual)
        deps[os.path.relpath(f,DEST).replace('\\','/')]=actual
    for file in ('wave9/seal.json','wave6/seal.json','margins/arrival-margin/seal.json','belief-rollout/closed-loop-worlds/seal.json'):
        f=RUN/file;add(f)
        for rel,digest in read(f)['files'].items():add(f.parent/rel,digest)
    static=RUN/'capacity-filter/paired-history/freeze.json';add(static)
    for file in ('paired.py','pair_common.py'):add(static.parent/file,read(static)['files'][file])
    for rel,digest in read(static)['parent_files'].items():
        if Path(rel).suffix.lower() in ('.dll','.bin','.pt','.py'):add(DIP/rel,digest)
    for f in P.glob('runtime-*.json'):
        for name,digest in read(f)['files'].items():add(DIP/name,digest)
    for rel in ('geodesics/geodesic-fuel/common.py','origin/arrival-arbitration/sources.py','origin/arrival-arbitration/banks.py',
                'inpainting/conditioned-layouts/common.py','inpainting/conditioned-layouts/conditioning.py','inpainting/conditioned-layouts/layout-weights.bin',
                'inpainting/conditioned-layouts/density.bin','belief-rollout/closed-loop-worlds/core.py','belief-rollout/closed-loop-worlds/native/world_draw.dll',
                'belief-rollout/closed-loop-worlds/native/paths.bin'):add(RUN/rel)
    variants=read(P/'freeze.json')['configs']
    for cfg in variants.values():
        name=cfg['file'];assert sha(P/name)==cfg['sha'];deps[name]=cfg['sha']
    for name in ('joint_entry.py','joint_model.py'):deps[name]=sha(P/name)
    write(P/'seal.json',dict(entry='joint_entry.py',loader='load(bytes)',weights='selection.json',output='scores(ordinary_view), eight floats in maze.interface.Move order',
                reset='Construct a new instance for each map. Its only episode state is the preceding pair of real F/R readings. All shared caches depend only on complete public inputs or explicit hypothetical worlds.',
                root='DIPLOM_ROOT, default C:/Users/David/University/Diplom',files=deps,
                executable_policy='joint-H24',registered_variants=variants,promotion=read(P/'results.json')['promotion']))
def manifest():
    seal()
    ignore={'delivery.json','export-check.json','submitted.json','published-smoke.json'}
    files=[f for f in P.rglob('*') if f.is_file() and f.name not in ignore and f.suffix in {'.py','.md','.json','.jsonl','.txt','.zip'} and '__pycache__' not in f.parts]
    write(P/'delivery.json',dict(destination=str(DEST),files={f.relative_to(P).as_posix():sha(f) for f in sorted(files)},bytes=sum(f.stat().st_size for f in files)))
def copy():
    m=read(P/'delivery.json');assert Path(m['destination']).resolve()==DEST.resolve()
    files={**m['files'],'delivery.json':sha(P/'delivery.json')}
    for rel,digest in files.items():
        src=(P/rel).resolve();dst=(DEST/rel).resolve();assert src.is_relative_to(P) and dst.is_relative_to(DEST.resolve()) and sha(src)==digest
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists() or sha(dst)!=digest:shutil.copy2(src,dst)
        assert sha(dst)==digest
    trans=read(DEST/'seal.json')['files']
    for rel,digest in trans.items():
        f=(DEST/rel).resolve();assert f.is_relative_to(DIP.resolve()) and sha(f)==digest,(f,digest)
    write(P/'export-check.json',dict(destination=str(DEST),manifest=files['delivery.json'],verified_files=len(files),transitive=len(trans),bytes=m['bytes']))
    shutil.copy2(P/'export-check.json',DEST/'export-check.json');assert sha(P/'export-check.json')==sha(DEST/'export-check.json');print('verified',len(files),len(trans),files['delivery.json'])
def send_smoke():
    f=P/'published-smoke.json';assert read(f)['passed'];assert read(f)['manifest']==sha(DEST/'delivery.json')
    shutil.copy2(f,DEST/f.name);assert sha(f)==sha(DEST/f.name)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('manifest','copy','send-smoke'));m=p.parse_args().mode
    {'manifest':manifest,'copy':copy,'send-smoke':send_smoke}[m]()
