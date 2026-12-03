"""Mirror the fixed wave9 closure and register both matched runtime selections."""
import json,os
from banks import HERE,DIP,SUITE,SOURCE,digest,save
def main():
    parent=SUITE/'wave9';dest=SUITE/'directions/family-fuel';p=json.loads((parent/'seal.json').read_bytes());freeze=json.loads((HERE/'freeze.json').read_bytes());assert digest(parent/'seal.json')==freeze['parent']
    def ref(q):return os.path.relpath(q.resolve(),dest).replace('\\','/')
    files={}
    for n,h in p['files'].items():
        q=(parent/n).resolve();assert q.is_relative_to(DIP) and digest(q)==h;files[ref(q)]=h
    files[ref(parent/'seal.json')]=freeze['parent'];files.update(freeze['runtime']);files['freeze.json']=digest(HERE/'freeze.json')
    for n,h in freeze['runtime'].items():assert digest(HERE/n)==h
    for item,h in json.loads((HERE/'runtime-trace.json').read_bytes())['used'].items():
        scope,n=item.split('/',1)
        if scope=='local':assert digest(HERE/n)==h;files[n]=h
        else:q=DIP/n;assert digest(q)==h;files[ref(q)]=h
    extra={ref(parent/n):h for n,h in p['extra_train'].items()};extra[ref(SOURCE)]=digest(SOURCE)
    for bank in ('pick','first','second'):extra[bank+'-maps.jsonl']=digest(HERE/(bank+'-maps.jsonl'))
    for name,entry in [('family','selection.json'),('ordinary','ordinary-selection.json')]:
        own={**files,entry:digest(HERE/entry)};save(HERE/('seal.json' if name=='family' else 'ordinary-seal.json'),dict(entry='fuel_entry',weights=entry,pythonpath=['.'],files=dict(sorted(own.items())),extra_train=extra,parent_seal=freeze['parent'],research_freeze=digest(HERE/'freeze.json'),arm=name,smoke=dict(source='first-maps.jsonl',sequences='smoke-first.jsonl',n=100,sha256=digest(HERE/'smoke-first.jsonl'))))
    print('family seal',digest(HERE/'seal.json'),'ordinary seal',digest(HERE/'ordinary-seal.json'),flush=True)
if __name__=='__main__':main()
