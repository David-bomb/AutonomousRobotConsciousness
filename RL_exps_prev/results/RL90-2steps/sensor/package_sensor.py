"""Упаковка воспроизводимого комплекта и журналов. Имена выходов задаёт исследователь."""
from pathlib import Path
from hashlib import sha256
import argparse,json,os,shutil,zipfile
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))

def hash_file(path):
    with path.open('rb') as stream:
        from hashlib import file_digest
        return file_digest(stream,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--dev',required=True);p.add_argument('--more',default='');a=p.parse_args();out=HERE/'release';out.mkdir(exist_ok=True)
    if (HERE/a.model).resolve() != (HERE/'council.pt').resolve():
        shutil.copy2(HERE/a.model,HERE/'council.pt')
    stages=['samples1','samples2','worlds1','worlds2','causal1','fork_geometry','select1','hybrid1','hybrid2','terminal1','dev1','dev2','council_prefix','council_terminal',a.dev]+[s for s in a.more.split(',') if s]
    archive=out/'research-data.zip';tmp=out/'research-data.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in sorted(set(stages)):
            base=HERE/name
            if not base.exists():raise FileNotFoundError(base)
            for f in sorted(base.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(HERE).as_posix())
        for f in sorted(HERE.glob('*.pt')):z.write(f,f.name)
        for f in sorted(HERE.glob('*.json')):z.write(f,f.name)
        for name,relative in [('original-train','E-0016/data/train.jsonl'),('aux-train','E-0016/sequence/train.jsonl'),('dev','E-0016/data/dev.jsonl')]:z.write(ROOT/'results'/relative,'source-banks/'+name+'.jsonl')
    tmp.replace(archive)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(Path(name).name!='attempt.key' for name in z.namelist())
        for name in ('original-train','aux-train','dev'):
            assert f'source-banks/{name}.jsonl' in z.namelist()
    sources=['sensor_policy.py','sensor_council.py','sensor_train.py','sensor_search.py','sensor_hybrid.py','sensor_causal.py','sensor_council_fit.py','sensor_council_eval.py','audit_geometry.py','audit_sensor.py','audit_runtime.py','package_sensor.py','beliefs.cpp','induced.cpp','build.cmd','build_induced.cmd','build_mission.cmd','beliefs.dll','induced.dll','method.md','replay-audit.json','geometry-audit.json','runtime-audit.json','result.json']
    sources+=['sensor_complete_alternatives.py','sensor_ensemble.py','summarize_release.py','extra_banks.py','audit_banks.py','bank-audit.json','frozen32.json']
    if (HERE/'mission_beliefs.dll').exists():sources+=['mission_beliefs.dll']
    for name in sources:shutil.copy2(HERE/name,out/name)
    shutil.copy2(HERE/a.model,out/'council.pt')
    reg={'model':'council.pt','selected_source':a.model,'development_run':a.dev,'files':{f.name:hash_file(f) for f in sorted(out.iterdir()) if f.is_file() and f.name!='registration.json'}}
    (out/'registration.json').write_text(json.dumps(reg,indent=2,ensure_ascii=False),encoding='utf8');print('manifest',len(reg['files']),reg['files']['council.pt'],reg['files'][archive.name],flush=True)
if __name__=='__main__':main()
