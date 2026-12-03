"""Launch the delivered adapter from its external path and recheck held physical behavior."""
import hashlib,importlib.util,json,sys,zipfile
from pathlib import Path
from banks import P,write,sha,DIP
D=DIP/'results/RL90-2steps/history-future/joint-w9'
def read(p):return json.loads(p.read_bytes())
def main():
    spec=importlib.util.spec_from_file_location('_released_joint_entry',D/'joint_entry.py');entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    j=sys.modules['_diplom_joint_history_future_model'];assert Path(j.__file__).resolve()==(D/'joint_model.py').resolve()
    assert sha(D/'joint_entry.py')==sha(P/'joint_entry.py') and sha(D/'selection.json')==sha(P/'selection.json')
    blob=(D/'selection.json').read_bytes();evidence=[]
    if read(D/'physical-gate.json')['prospective']:
        for bank in ('pick','first','second'):
            rows=[json.loads(l) for l in (D/'banks'/(bank+'.jsonl')).read_bytes().splitlines()]
            trips=[read(f) for f in sorted((D/('physical-'+bank)).glob('*.json'))]
            for mode,name in [('joint-H24','selection.json'),('raw-H24','selection-raw-H24.json')]:
                changed=[r for r in trips if r['arms'][mode]['edits']];config=(D/name).read_bytes()
                for r in [*changed[:2],next(r for r in trips if not r['arms'][mode]['edits'])]:
                    model=entry.load(config);assert model.previous==(None,None)
                    row=rows[r['index']];env=j.pc.env(row);actions=bytearray()
                    while env.status is j.Status.RUNNING:
                        q=model.scores(env.view);a=int(q.argmax());actions.append(a);env.step(j.MOVES[a])
                    ref=r['arms'][mode];assert actions.hex()==ref['actions'] and env.status.name==ref['status']
                    evidence.append(dict(mode=mode,bank=bank,geometry=row['geometry'],status=env.status.name,steps=len(actions),edits=len(ref['edits']),commands_sha=hashlib.sha256(actions).hexdigest()))
    else:
        folder=D/'historical';rows=[read(f) for f in sorted(folder.glob('*.json'))];rows.sort(key=lambda r:(r['prediction']['actions']['4']['joint-H24']==r['prediction']['own'],r['id']))
        with zipfile.ZipFile(D/'legacy-sources.zip') as ar:
            for r in [rows[0],rows[-1]]:
                row=json.loads(ar.read('maps/'+r['geometry']+'.json'));path=bytes.fromhex(json.loads(ar.read('trips/'+r['id']+'.json'))['parent'])
                env=j.pc.env(row);model=entry.load(blob);assert model.previous==(None,None)
                for a in path[:r['step']]:model.scores(env.view);env.step(j.MOVES[a])
                assert int(model.scores(env.view).argmax())==r['prediction']['actions']['4']['joint-H24']
                evidence.append(dict(case=r['id'],step=r['step']))
    write(P/'published-smoke.json',dict(passed=True,manifest=sha(D/'delivery.json'),entry=sha(D/'joint_entry.py'),examples=evidence))
    print('published ABI verified',len(evidence),flush=True)
if __name__=='__main__':main()
