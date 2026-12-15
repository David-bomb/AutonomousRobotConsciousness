"""Reexecute true physical episodes through the published loader in a clean interpreter."""
import hashlib,importlib.util
from common_run import *
def main():
    sp=importlib.util.spec_from_file_location('_raw_replication_released_entry',DST/'entry.py');entry=importlib.util.module_from_spec(sp);sp.loader.exec_module(entry)
    model=sys.modules['_diplom_joint_history_future_model'];assert Path(model.__file__).resolve()==(DST/'joint_model.py').resolve()
    cfg=read(DST/'freeze.json')['modes'];passed=read(DST/'primary-results.json')['passed'];banks=['893355101','893355102']
    if passed:banks+=['893355111','893355112','893355113','893355114','dev']
    records=[]
    for bank in banks:
        f=DIP/'results/E-0016/data/dev.jsonl' if bank=='dev' else DST/'banks'/(bank+'.jsonl')
        rr=[json.loads(x) for x in f.read_bytes().splitlines()];tr=[read(path) for path in sorted((DST/('physical-'+bank)).glob('*.json'))];assert len(tr)==100
        decisive=[z for z in tr if (z['arms']['raw-H24']['status']=='SUCCESS')!=(z['arms']['wave9']['status']=='SUCCESS')]
        chosen={z['index']:z for z in [*decisive[:2],next(z for z in tr if not z['arms']['raw-H24']['edits']),next((z for z in tr if z['arms']['raw-H24']['edits']),tr[0])]}
        for i,z in chosen.items():
            for mode in ('raw-H24','wave9','joint-H24'):
                b=(DST/cfg[mode]['file']).read_bytes();assert hashlib.sha256(b).hexdigest()==cfg[mode]['sha256'];c=entry.load(b);assert c.previous==(None,None)
                env=model.pc.env(rr[i]);commands=bytearray()
                while env.status is model.Status.RUNNING:
                    a=int(c.scores(env.view).argmax());commands.append(a);env.step(model.MOVES[a])
                previous=z['arms'][mode];assert commands.hex()==previous['actions'] and env.status.name==previous['status']
                records.append(dict(bank=bank,index=i,mode=mode,geometry=z['geometry'],status=env.status.name,steps=len(commands),sha=hashlib.sha256(commands).hexdigest()))
    write(P/'published-smoke.json',dict(passed=True,manifest=sha(DST/'delivery.json'),runs=records));print(len(records),'published full trips reproduced')
if __name__=='__main__':main()
