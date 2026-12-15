"""Publish the fixed callable runtime for independent verification while secondary experiments continue."""
import json,shutil
from publish import P,DIP,DST,sha,write
def main():
    seal=json.loads((P/'seal.json').read_bytes());own=[k for k in seal['files'] if not k.startswith('../')]
    names=own+['seal.json','runtime-provenance.json','smoke-observations.json','runtime_smoke.py','analysis.py','prospective-freeze.json','protocol.json','rule.json']
    for rel in names:
        src=(P/rel).resolve();dest=(DST/rel).resolve();assert src.is_relative_to(P.resolve()) and dest.is_relative_to(DST.resolve())
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or sha(dest)!=sha(src):shutil.copy2(src,dest)
        assert sha(dest)==sha(src)
    for rel,h in seal['files'].items():
        p=(DST/rel).resolve();assert p.is_relative_to(DIP.resolve()) and sha(p)==h
    write(P/'runtime-export-check.json',dict(seal=sha(P/'seal.json'),destination=str(DST),transitive=len(seal['files']),files=names));shutil.copy2(P/'runtime-export-check.json',DST/'runtime-export-check.json')
    print('verified callable runtime',sha(P/'seal.json'),len(seal['files']),flush=True)
if __name__=='__main__':main()
