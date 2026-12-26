"""Only H33's full consumed tape. The second decision teacher is always taken at 4096."""
from online109 import *
def extend(arm):
    check(arm in ('old','new'),'arm')
    e=runtime(setup(True))
    c=course_of(e,'H33',arm)
    points=mount()['branches']['H33']['points']
    c.steps=sorted(map(int,points))
    c.configs=[points[str(b)]['config']['config']for b in c.steps]
    check(all(cfg==dict(c.cfg,budget=b) for cfg,b in zip(c.configs,c.steps)),'cfg')
    check(digest(c.donor)==read(BR/('H29-'+arm)/'closed.json')['points']['2048']['weights'],'H29')
    c.special=dict(initial="fresh Adam from same-arm H29@2048",driver=digest(Path(__file__)))
    execute(e,c)
if __name__=="__main__":extend(sys.argv[1])
