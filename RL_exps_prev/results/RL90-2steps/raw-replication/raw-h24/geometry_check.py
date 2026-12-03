"""Cross-check geometry against a separately registered inventory before prospective starts."""
import argparse,hashlib
from common_run import *
from register import fingerprints
def main(files):
    ours=fingerprints(P/'geometry.txt');before=fingerprints(P/'excluded.txt');all_new=set();registry=read(P/'banks.json')
    for seed,info in registry['banks'].items():
        f=P/'banks'/(seed+'.jsonl');ids=fingerprints(f);assert len(ids)==100 and not ids&all_new and not ids&before
        assert sha(f)==info['sha256'];all_new|=ids
    assert ours==all_new and len(ours)==600;entries={};peer_union=set()
    for f in files:
        f=Path(f).resolve();assert f.is_relative_to((LAB/'projects/diplom-rl90-mandatory-descent/critical-fuel').resolve())
        ids=fingerprints(f);assert ids and len(ours&ids)==0 and all(len(s)==64 for s in ids)
        peer_union.update(ids);entries[f.relative_to(LAB).as_posix()]=dict(sha=sha(f),count=len(ids),intersection=0)
    assert entries
    write(P/'concurrent-check.json',dict(passed=True,ours=len(ours),prior=len(before),peer_unique=len(peer_union),own_sha=sha(P/'geometry.txt'),sources=entries))
    print('concurrent geometry clear',entries)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');main(p.parse_args().files)
