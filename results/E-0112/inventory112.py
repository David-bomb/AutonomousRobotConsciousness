from scope112 import *
import collections,shutil
def inputs():
    files=set()
    def add(p):
        if permitted(p) and p.is_file():
            require(not p.is_symlink() and p.resolve()==p,str(p))
            files.add(p)
    def allfiles(dir,pat):
        for p in dir.glob(pat):add(p)
    for i in [18,*range(93,112)]:
        for ext in ('*.py','*.cpp','*.h','*.cu','*.pyd','*.c'):
            allfiles(e(i),ext)
    allfiles(D/'maze','*.py')
    for s in ('E-0018/data/dev.jsonl','E-0093/data/train.jsonl','E-0095/data/train.jsonl','E-0096/train.jsonl','E-0099/train.json','E-0100/training-bank.json','E-0105/audit-20261217/chain.json','E-0103/review-20261216/lineage.json','E-0108/priorities.json','E-0109/support-v1/manifest.json','E-0109/comparisons/bounds.json','E-0110/complete.json','E-0111/complete.json','E-0111/handoff.json'):add(R/s)
    for f in read(e(105)/'registration.json')['sources']:
        if 'legacy-evaluations' not in f:add(D/f)
    for i in (107,108,109,110,111):
        m=e(i)/'archive-v1/manifest.json'
        if not m.exists():m=next(e(i).glob('archive*/manifest.json'))
        add(m)
        for f in read(m)['files']:
            if f.startswith(('results/','maze/')) and not f.endswith(('.zip','.tar','.7z')):add(D/f)
    for f in read(e(109)/'support-v1/manifest.json')['files']:add(D/f)
    for p in [e(96)/'excess-v1',e(99)/'uniform-80',e(100),e(101)/'grpo-mixed-low',e(101)/'grpo-mixed-normal',e(101)/'grpo-adaptive-distance',e(102)/'scratch',e(102)/'sarsa',e(104)/'frozen',e(104)/'adaptive',e(105)/'A/scratch',e(105)/'B/scratch']:
        sub=[p]+[a for a in p.glob('[bp]*') if re.match(r'^(?:b(?:lock-)?\d+|p\d+-n)',a.name)]
        for a in sub:
            for n in ('plan.json','config.json','train.jsonl','registered.json','train-result.json','weights.pt','state.pt.gz','initial.pt','registration.json','short-maps.json','current-maps.json','retry.json','decisions.json','levels.json','changes.json','retries.json','bands.json'):
                add(a/n)
    for i in (94,95,96,98,99,100,101,102,103,104,105,106,107,108,109,110,111):
        for pat in ('registration.json','source-revision*.json','*.pyd','*train*.json','*train*.jsonl'):allfiles(e(i),pat)
    for i in (96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111):
        # Exclude all assessment subtrees before descending. No inspection of unrelated archives.
        for root,dirs,ff in os.walk(e(i)):
            p=Path(root)
            dirs[:]=[d for d in dirs if permitted(p/d) and not re.search(r'(?:^\.|owner|(?:test|valid|official|held|probe|archive|stages?|val|closed|diverse|dev|benchmark|report|assess|compare|checks?)(?:-|$)|^__|^build|^dist$|^cache|^temp|^tickets|^figures|^gallery|^analysis|^trajectories|^parts$|^docs|^plots)',d,re.I) and not (p/d).is_symlink() and not (p/d).is_junction()]
            for f in ff:
                if f.lower().endswith(('.pt','.pth','.pt.gz','.safetensors','.ckpt')):add(p/f)
                if i==103 and f in ('config.json','registration.json','data-registration.json','groups.jsonl','state.json','run.json'):add(p/f)
                if i>=106 and f in ('COMMIT','receipt.json','registration.json','run.json','groups.jsonl','closed.json'):add(p/f)
    for n in ('native-exposure','elite-initialization','family-frontier','achieved-elite','achieved-goal-diversity','native-archive-256','service-cut-native-bank'):
        for f in ('result.json','data.json','train.json','registration.json','data-registration.json','snapshot-list.json','through-registered.json','success-inventory.json','success-registration-v2.json'):add(F/n/f)
    for item in read(e(105)/'audit-20261217/chain.json')['nodes'].values():add(D/item['path'])
    return files
if __name__=='__main__':
    files=inputs(); records={name(p):p.stat().st_size for p in sorted(files)}
    report=collections.Counter()
    for f,n in records.items():report[(f.split('/')[1] if f.startswith('results') else 'other',Path(f).suffix)]+=n
    print(len(files),sum(records.values()),shutil.disk_usage(D).free,report.most_common(24))
    for f,n in sorted(records.items(),key=lambda x:-x[1])[:9]:print(n,f)
    save(X/'inventory.json',records)
