"""M-58. Pin the source selected by registered() before the training imports."""
from scope112 import *
import cutlist112
ENTRY=Path(__file__)
INDEX=X/'checks/selected-definitions/bbb587f8d9/inspection.json'
HASH='19dfbdabdbbd5b68cee9c99263bf96d98e928e9fa69b0ac16f85dea031d382f0'
VERSION=e(110)/'archive-v1/registered'
def verify():
    require(digest(INDEX)==HASH,'selection inventory changed')
    d=read(INDEX)
    require(digest(X/'picks112.py')==d['script'],'resolution procedure')
    for f,h in d['files'].items():
        p=D/f
        require(p.parent in (X,VERSION,F) and p.suffix=='.py'and permitted(p)and p.resolve()==p and digest(p)==h,'changed code '+f)
    for t in d['calls']:
        stem=Path(t['source']).name
        p=VERSION/stem
        try:p.stat()
        except FileNotFoundError:p=F/stem
        require(p.is_file()and name(p)==t['actual']and name(p)in d['files'],'selection changed')
        if not t['same']:
            require(stem=='pooled_groups.py'and d['files'][name(p)]=='3eb07197acec3259c8544132efd714e4779f1973cef73076aa10eb41c20a3392','unapproved definition')
    return dict(inventory=HASH,pin=digest(ENTRY),calls=len(d['calls']),files=len(d['files']))
