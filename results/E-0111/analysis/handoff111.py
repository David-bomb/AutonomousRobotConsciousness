"""Recompute the supplementary teacher/student comparison from the sealed 308 files."""
import sys
from pathlib import Path
src=Path(__file__).resolve()
sys.path.insert(0,str(src.parents[1]))
from summarize111 import X,D,read,filesame,digest,arms,bind
from v1.handoff111 import compare
def main():
    proof=src.parent/'v1'/'handoff.json'
    first=read(filesame(proof,'a715b4a291685667371966b85f46b9cb2c7dcefa931fd666399a36e5660c24f2'))
    filesame(src.parent/'v1'/'handoff111.py',first['source'])
    c=read(filesame(X/'complete.json',first['complete']))
    for f,h in c['files'].items():filesame(D/f,h)
    out={}
    for a in arms:
        z=read(X/'results'/f'{a}.json')
        out[a]={s:compare(z['scores'],['RN49','U_'+s[0],'E50_'+s,'M1_'+s]) for s in ['fa','aa','ga','oa']}
        print(a,out[a]['oa']['metrics'])
    assert out==first['by_arm']
    print(bind(X/'handoff.json',dict(complete=first['complete'],source=digest(src),
        compare=first['source'],previous=digest(proof),by_arm=out)))
if __name__=='__main__':
    assert __debug__
    main()
