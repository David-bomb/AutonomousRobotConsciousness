from pathlib import Path
from hashlib import file_digest
from itertools import islice
import os,json,shutil,zipfile,sys,platform
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))
SCRIPTS=['controller.py','common.py','topology.py','value_model.py','fork_model.py','station_model.py','physical.py','terminal_forks.py','train_head.py','fit_terminal.py','fit_prior.py','collect.py','collect_station.py','fit_station.py','audit_completions.py','audit_probe.py','audit_stock.py','audit_station_condition.py','audit_banks.py','audit_families.py','audit_teacher.py','audit_rebuild.py','audit_trips.py','audit_primary_api.py','verify_candidate.py','audit_ancestry.py','static_check.py','partial.py','nominate_original.py','freeze_primary.py','register_secondary.py','select_secondary.py','finalize.py','frozen_dev.py','loop_physical.py','summarize_topology.py','package_release.py']
NATIVE=['topo.cpp','train_routes.cpp','guided.inc','stock.inc','family.inc','probe.inc','loop.inc','topo.dll','guided.dll','connected.dll','joint.dll','family.dll','station.dll','probe.dll','loopfixed.dll','train_routes.dll','build.cmd','build_guided.cmd','build_connected.cmd','build_joint.cmd','build_family.cmd','build_station.cmd','build_probe.cmd','build_loop.cmd','build_train_routes.cmd','check_native.cmd','rebuild_check.cmd']
DATA=['maps.bin','maps6400.bin','head.npz','station.npz','terminal.npz','pilot.npz','station-no-stock.npz']
STAGES=['control96','initial96','teacher800','fitted96','static320','stock240','family240','posterior-examples','family-examples','loop-examples','probe240','site8000','terminal320','api-check','sequence-primary100','sequence-primary-next100','reserved80','sequence-select100','dev-final','loop48','freeze-joint']
ROOT_DOCS=['result.json','ancestry.json','replay-audit.json','api-audit.json','teacher-audit.json','families-audit.json','loop-audit.json','banks-checked.json','final-freeze.json','original-nomination.json','sequence-primary-plan.json','secondary-trial-plan.json','loop-physical-plan.json','final-rule.json','selection-for-sequence.json','terminal-partial.json','station-stock-ablation.json','selected-api.json','rebuild-audit.json']
def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def J(f):return json.loads((HERE/f).read_bytes())
def cp(a,b):b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a,b)
def bundle(source,output):
    output.mkdir(parents=True,exist_ok=True)
    for f in sorted(source.iterdir()):
        if f.is_file():cp(f,output/f.name)
def build_readme(data):
    p=data['primary'];final=data['final_dev'];s=data['physical_summaries'];lines=['| Выборка | Wave4 | jointPlan | Первый сервис, wave4 / jointPlan | Оба сервиса, wave4 / jointPlan |','|---|---:|---:|---:|---:|'];labels=[('Исходный подбор, 96','fitted96'),('Первая сотня sequence','sequence-primary100'),('Вторая сотня sequence','sequence-primary-next100'),('Новая группа отбора sequence','sequence-select100'),('Общий dev после фиксации','dev-final')]
    for title,k in labels:
        a=p[k]['summary']['control'];b=p[k]['summary']['jointPlan'];lines.append(f"| {title} | {a['success']} | {b['success']} | {a['first']} / {b['first']} | {a['both']} / {b['both']} |")
    winner=data['candidate'];w=final['summary'][winner];c=final['summary']['control'];original=s['reserved80'];third=s['sequence-select100']
    training='В исходном резерве {0} завершил {1} из 80 поездок против {2} у wave4. На третьей сотне sequence результат составил {3} против {4}.'.format(winner,original[winner]['outcomes'].get('SUCCESS',0),original['control']['outcomes'].get('SUCCESS',0),third[winner]['outcomes'].get('SUCCESS',0),third['control']['outcomes'].get('SUCCESS',0))
    lines+=['',f"По зафиксированному учебному правилу итоговым выбран `{winner}`. {training} На dev физически завершены {w['success']} из 100 поездок при {c['success']} у контрольной wave4. Поимённое сравнение даёт {len(final['rescued'])} возвратов и {len(final['lost'])} потерь. На общем dev больше всего финишей у первичной заморозки jointPlan. Обе версии доступны отдельно. Независимая центральная квалификация директора оформляется отдельно."]
    rows=['Физическая абляция проведена на 80 других картах исходного train. В каждой паре сохранены одни и те же начальные условия.','', '| Исходное правило | Добавка | Финиши до / после | Возвращено / потеряно |','|---|---|---:|---:|']
    for name,d in data['probe_pairwise'].items():
        a,b=d['policies'];rows.append(f"| `{a}` | `{b}` | {d['summary'][a]['success']} / {d['summary'][b]['success']} | {len(d['rescued'])} / {len(d['lost'])} |")
    rows+=['','При жёстком учёте формы петель на следующих 48 исходных учебных картах получены такие физические результаты.','', '| Исходное правило | Исправленные петли | Финиши до / после | Возвращено / потеряно |','|---|---|---:|---:|']
    for d in data['fixed_loops_pairwise'].values():
        a,b=d['policies'];rows.append(f"| `{a}` | `{b}` | {d['summary'][a]['success']} / {d['summary'][b]['success']} | {len(d['rescued'])} / {len(d['lost'])} |")
    return (HERE/'method-template.md').read_text(encoding='utf-8-sig').replace('@@OUTCOMES@@','\n'.join(lines)).replace('@@ABLATION@@','\n'.join(rows))

def main():
    import numpy,torch
    out=HERE/'release';out.mkdir(exist_ok=True);raw=out/'research-data.zip';tmp=out/'research-data.tmp';reg=J('final-freeze.json');stages=STAGES+(['freeze-secondary'] if reg['frozen']!='freeze-joint' else []);src=ROOT/'results/E-0016'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name in stages:
            folder=HERE/name
            if not folder.exists():raise FileNotFoundError(folder)
            for f in sorted(folder.rglob('*')):
                if f.is_file() and f.suffix not in ('.tmp','.pyc'):archive.write(f,f.relative_to(HERE).as_posix())
        for f in sorted(HERE.glob('*.json')):archive.write(f,f.name)
        archive.write(HERE/'method-template.md','method-template.md')
        origins=[('data/train.jsonl','original-train.jsonl',800),('sequence/train.jsonl','sequence-train.jsonl',1600),('sequence/spatial/large.jsonl','large-first8000.jsonl',8000),('data/dev.jsonl','dev.jsonl',100)]
        for f,alias,count in origins:
            with (src/f).open('rb') as s,archive.open('source-banks/'+alias,'w') as t:
                n=0
                for line in islice(s,count):t.write(line);n+=1
                assert n==count
        lineage=ROOT/'results/RL90-2steps/transfer/first-choice/path-head-training-names.json';lineage=lineage if lineage.is_file() else HERE/'source-banks/path-head-training-names.json';archive.write(lineage,'source-banks/path-head-training-names.json')
    tmp.replace(raw)
    with zipfile.ZipFile(raw) as z:
        assert z.testzip() is None
        assert not any(Path(n).name=='attempt.key' for n in z.namelist());members=len(z.namelist())
    for name in SCRIPTS+NATIVE+DATA:cp(HERE/name,out/'experiment'/name)
    for name in ROOT_DOCS:cp(HERE/name,out/name)
    cp(HERE/'controller.py',out/'controller.py');bundle(HERE/'freeze-joint',out/'primary');choice='primary'
    if reg['frozen']!='freeze-joint':choice='selected';bundle(HERE/reg['frozen'],out/choice)
    (out/'candidate.json').write_text(json.dumps({'directory':choice,'name':reg['candidate'],'seal':reg['seal'],'primary':'primary'},indent=2),encoding='utf8');(out/'README.md').write_text(build_readme(J('result.json')),encoding='utf8')
    manifest={'policy':choice,'name':reg['candidate'],'primary_seal':digest(out/'primary/seal.json'),'selected_seal':reg['seal'],'archive_members':members,'archive_bytes':raw.stat().st_size,'environment':{'python':platform.python_version(),'numpy':numpy.__version__,'torch':torch.__version__,'architecture':platform.machine()},'wave4_seal':digest(ROOT/'results/RL90-2steps/wave4/seal.json'),'files':{f.relative_to(out).as_posix():digest(f) for f in sorted(out.rglob('*')) if f.is_file() and f.name!='registration.json' and '__pycache__' not in f.parts}};(out/'registration.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');print('sealed',len(manifest['files']),raw.stat().st_size,manifest['files'][raw.name],flush=True)
if __name__=='__main__':main()







