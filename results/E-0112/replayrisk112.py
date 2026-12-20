"""M-42. Two identical dispatches to the original action_dev with a synthetic one-step environment only."""
from scope112 import *
import cutlist112,early112 as early,torch
from unittest.mock import patch
import contextlib
ENTRY=Path(__file__);BASE=X/'checks/trial-duplication'/digest(ENTRY)[:10]
class Net:
    code='mock-actor'
    def eval(self):return self
    def __call__(self,n):return torch.zeros((n,8))
@contextlib.contextmanager
def toy():
    counts=dict(created=0,commands=0,forwards=0)
    class Ride:
        def __init__(self,r):
            self.r=r;counts['created']+=1
        def view(self):return self.r['name']
        def step(self,a):
            require(a==0,'action')
            counts['commands']+=1
            return 0,True
        def record(self):return dict(name=self.r['name'],steps=1,success=1,commands='0',bumps=0)
    def inputs(q):
        require(q=='dev','only synthetic dev')
        return [dict(name='synthetic-'+str(j))for j in range(100)]
    def batch(rows,device):
        require(device=='cuda','caller only')
        counts['forwards']+=1
        return (len(rows),)
    with patch.multiple(early.course,assess_rows=inputs,CourseRide=Ride),patch.multiple(early,net_digest=lambda n:n.code,
            batch=batch,observation=lambda x:x):
        yield counts
def run():
    with toy()as counts:
        a=early.action_dev(Net(),BASE/'copy');first=counts.copy()
        b=early.action_dev(Net(),BASE/'copy')
        require(a==b and first['commands']==100 and counts['commands']==200,'no repeat')
        p=save(BASE/'verified.json',dict(before=first,after=counts,result=a,same=a==b,entry=digest(ENTRY),
             method=digest(Path(early.__file__)),scope='Synthetic, two explicit calls. Does not imply prior historical repetitions.'))
        print(name(BASE),p,first,counts)
if __name__=='__main__':run()
