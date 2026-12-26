from final110 import *
from restricted110 import execute
if __name__=='__main__':
    e=runtime(setup(True))
    check(all((BR/('R45-'+a)/'closed.json').exists()for a in ARMS),'R45 is incomplete')
    for k in nodes[nodes.index('T46'):]:
        for a in ARMS:
            if (BR/(k+'-'+a)/'closed.json').exists():continue
            if online(k):
                random.seed(seed(k))
                np.random.seed(seed(k))
                execute(e,course_of(e,k,a))
            else:fit(e,k,a,create)
        if sys.argv[1:]==[k]:break
