"""H-22/L-04. Check concrete imports for late and auxiliary runs against the original warnings."""
from scope112 import *
import cutlist112
import stagebindings112 as stage
from unittest.mock import patch
ENTRY=Path(__file__)
INITIAL=stage.audit.PATH/'scope-e78d6f8db769.json'
ACTIVE='actualview anchorservice columnproof directionlive intakegate llarchive llbudget llequal llforecast llimpact llpack llpaths llprop originrows prefixpairs'.split()
def main(more):
    doc=read(INITIAL)
    require(digest(INITIAL).startswith('e78d6f8db769') and doc['code']==digest(Path(stage.audit.__file__)),'previous scan')
    keys=list(dict.fromkeys([*stage.ACTIVE,*ACTIVE,*more]))
    require(all((X/(k+'112.py')).is_file()for k in keys),'registered modules')
    with patch.object(stage,'ACTIVE',keys):stage.main()
    which=list(dict.fromkeys([*stage.audit.ENTRIES,*keys]))
    x={p.stem:digest(p)for p in X.glob('*112.py')}
    records=[p for p in stage.audit.PATH.glob('scope-*.json') if read(p)['entrypoints']==which and read(p)['static_files']==x]
    require(len(records)==1,'unique audit')
    r=records[0];o=read(r)
    for k in ('static_shadowing','runtime_shadowing','unbound'):require(o[k]==doc[k],k)
    require(all(x[k]==v for k,v in doc['static_files'].items()),'source drift')
    require(set(x)-set(doc['static_files'])<=set(o['files'])|{ENTRY.stem},'unchecked new file')
    print(name(r),len(which),len(o['files']),len(x),'unchanged warning set')
if __name__=='__main__':main(sys.argv[1:])
