"""Пересчитать канонические отпечатки стен на восьми ориентациях учебных и dev-карт."""
from pathlib import Path
import hashlib,json,os
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))

def geometry(grid):
    walls=tuple(''.join('#' if c=='#' else '.' for c in line) for line in grid); variants=[]
    for _ in range(4):
        variants.extend(('\n'.join(walls),'\n'.join(reversed(walls))))
        walls=tuple(''.join(col) for col in zip(*walls[::-1]))
    return hashlib.sha256(min(variants).encode()).hexdigest()

def main():
    sets={};by_name={};files={}
    for name,rel in [('original','E-0016/data/train.jsonl'),('auxiliary','E-0016/sequence/train.jsonl'),('dev','E-0016/data/dev.jsonl')]:
        raw=(ROOT/'results'/rel).read_bytes();mapped=set();files[name]=hashlib.sha256(raw).hexdigest()
        for line in raw.splitlines():
            row=json.loads(line);g=geometry(row['grid']);assert g==row['geometry'] and g not in mapped and row['name'] not in by_name;by_name[row['name']]=g;mapped.add(g)
        sets[name]=mapped
    assert len(set.union(*sets.values()))==sum(map(len,sets.values()))
    def stage(n):
        entries=json.loads((HERE/n/'bank.json').read_bytes())['maps'];assert all(by_name[s]==g for s,g in entries);return {g for _,g in entries}
    training=stage('samples1')|stage('samples2')|stage('causal1');splits={'new_training_union':training}
    for n in ['select1','terminal1','all_select_bank','all_terminal_bank']:splits[n]=stage(n)
    splits['dev']=sets['dev'];assert len(set.union(*splits.values()))==sum(map(len,splits.values()))
    record=dict(source_sizes={k:len(s) for k,s in sets.items()},source_sha256=files,checked_geometries=len(by_name),evaluation_separation={k:len(s) for k,s in splits.items()},overlap=0);(HERE/'bank-audit.json').write_text(json.dumps(record,indent=2),encoding='utf8');print(record,flush=True)
if __name__=='__main__':main()
