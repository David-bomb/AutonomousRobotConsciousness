"""H-22. Resolve actual runtime names of the active controllers without invoking drivers."""
from scope112 import *
import cutlist112
import bindings112 as audit
from unittest.mock import patch
ENTRY=Path(__file__)
ACTIVE='safeexec launch suffixaccept drive_outlets census readproof continuity supplyproof preserve cutlist drive_matched matchedskills anchorcontrol anchorcheck anchortrace llbranch llroutes llcopy onward matchcheck boundaryreads excess fitgroups unseen prefixlink side corridor studentproof sideorigin skip classroom chainbook behavior exchange stagereads retro servicepath donor serviceintake way bankstart liveviews turnfit reencode shards phasefit end servicebank sealedfreeze joint sameparent footprint local lateclock plainmodels livehandoff liveorigin coreseal extraarchive union portable admit guide spread seedcut'.split()
def main():
    with patch.object(audit,'ENTRIES',list(dict.fromkeys([*audit.ENTRIES,*ACTIVE]))):audit.runtime()
    proofs=[]
    for p in audit.PATH.glob('scope-*.json'):
        q=read(p)
        if q['entrypoints']==list(dict.fromkeys([*audit.ENTRIES,*ACTIVE]))and q['static_files'].get(ENTRY.stem)==digest(ENTRY):
            if all(digest(X/(n+'.py'))==h for n,h in q['static_files'].items()):proofs.append(p)
    require(len(proofs)==1,'runtime witness')
    p=proofs[0]
    doc=read(p)
    require(all(n+'112'in doc['files']for n in ACTIVE),'coverage')
    require(digest(p)==sha(pack(doc)) and p.name=='scope-'+digest(p)[:12]+'.json','file hash')
    print(name(p),len(doc['entrypoints']),len(doc['files']),sum(doc['global_loads'].values()))
if __name__=='__main__':main()
