"""Catalogue explicit evidence referenced by the audit register. No directory discovery and no closed data.
Integrity of the cited evidence does not establish a causal or historical claim by itself.
"""
from scope112 import *
import cutlist112
import collections,re
HERE=Path(__file__)
OUT=X/'checks/register-index'/digest(HERE)[:10]
TASKS=D/'docs/tasks'
REGISTER=TASKS/'Audit Problems.md'
LOG=TASKS/'audit_journal.md'
IDS=r'(?<![A-Z0-9])(?:VH|H|M|L)-\d{2}(?!\d)'
RANK={'VH':'Very High','H':'High','M':'Medium','L':'Low'}
def parse():
    plain=REGISTER.read_text('utf-8-sig')
    entries={}
    for line in plain.splitlines():
        mat=re.match(r'^\| \[('+IDS+r')\]\(#([^)]+)\)',line)
        if not mat:continue
        code,anchor=mat.groups()
        rank=code.split('-')[0]
        parts=[x.strip()for x in line.split('|')]
        require(len(parts)==7 and parts[2].strip('*')==RANK[rank] and parts[3] and parts[4] and parts[5],'missing column '+code)
        require(code not in entries and len(re.findall(r'^### '+code+r'(?=\W|$)',plain,re.M))==1,'duplicate or missing issue '+code)
        require(anchor==('very-high' if rank=='VH'else code.lower()),'unexpected target '+code)
        links=re.findall(r'\]\(\.\./\.\./results/E-0112/([^)#]+)\)',parts[5])
        require(any(l.endswith('.json')for l in links),'evidence '+code)
        entries[code]=dict(priority=RANK[rank],difficulty=parts[3],subject=parts[4],snapshot=parts[5],
            href=name(REGISTER)+'#'+anchor,files=list(dict.fromkeys(links)))
    for group,minimum in zip(RANK,[1,34,44,7],strict=True):
        ids=[int(k.split('-')[1])for k in entries if k.split('-')[0]==group]
        require(len(ids)>=minimum and sorted(ids)==list(range(1,1+len(ids))),'coverage '+group)
    return entries
def allowed(fragment):
    require(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9._/-]*',fragment)and
            not any(c in ('.','..')for c in fragment.split('/')),'non-local reference')
    target=X/fragment
    require(permitted(target)and target.is_relative_to(X)and
        not fragment.endswith('-verification.json')and (not fragment.startswith('archive-v1/')or
        fragment in ('archive-v1/seal.json','archive-v1/manifest.json')),'excluded path')
    require(target.suffix.lower()in ('.json','.py','.md')or fragment.endswith('/')or
          fragment=='checks/train-cuts/a16ec78a9a/controls','explicit types')
    require(target.resolve()==target and not target.is_symlink(),'alias')
    return target
def inspect_evidence(fragment):
    t=allowed(fragment)
    if t.is_dir():return dict(type='directory reference',enumerated=False)
    require(t.is_file()and t.suffix in ('.json','.py','.md'),'missing file')
    sig=digest(t)
    if t.suffix=='.json':
        value=read(t)
        require(isinstance(value,(dict,list))and len(value)>0,'empty JSON '+fragment)
        require(sig==digest(t),'changed during inspection')
    return dict(type=t.suffix[1:],bytes=t.stat().st_size,sha256=sig)
def history():
    data=LOG.read_text('utf-8-sig');i=data.index('## 17 декабря · VH-01')
    return data[i:].encode('utf-8')
def count(entries):
    return dict(collections.Counter(v['priority']for v in entries.values()))
def provenance(entries,body):
    records=collections.defaultdict(list)
    for position,line in enumerate(body.decode('utf-8').splitlines(),1):
        for k in set(re.findall(IDS,line)):
            records[k].append(dict(line_in_history=position,sha=sha(line.encode('utf-8'))))
    for k,item in entries.items():
        require(records[k],'missing journal entry '+k)
        item['journal_mentions']=records[k]
def catalogue():
    entries=parse()
    files={f:inspect_evidence(f)for f in sorted(set(f for r in entries.values()for f in r['files']))}
    return entries,files
def run(mode):
    require(mode in ('check','seal','verify'),'unknown mode')
    entries,files=catalogue();body=history()
    if mode=='verify':
        index=read(OUT/'evidence.json')
        body=body[:index['journal']['bytes']]
    provenance(entries,body)
    obj=dict(driver=digest(HERE),register=name(REGISTER),journal=dict(file=name(LOG),start='## 17 декабря · VH-01',
         bytes=len(body),prefix=sha(body)),issues=entries,counts=count(entries),references=files,contract=
         'Register snapshot, journal prefix and SHA-256 of named local files. Directories are links only. This is coverage, not an assertion that all historical facts were recoverable.')
    if mode=='seal':
        h=save(OUT/'evidence.json',obj)
        save(OUT/'seal.json',dict(sha256=h,count=len(entries),references=len(files)))
    if mode=='verify':
        require(read(OUT/'seal.json')==dict(sha256=digest(OUT/'evidence.json'),count=len(entries),references=len(files))
             and index==obj,'register, journal or evidence drift')
    print(mode,name(OUT),len(entries),count(entries),len(files),collections.Counter(x['type']for x in files.values()),flush=True)
if __name__=='__main__':run(sys.argv[1])
