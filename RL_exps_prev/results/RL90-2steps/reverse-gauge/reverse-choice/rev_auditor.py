"""Recompute selection, terminal physics and original stock proposals on separate processes."""
import time
from rev_pipeline import HERE,child,check
def main():
    for split,num in [('fit',3200),('val',800)]:
        while len(list((HERE/'branches').glob(split+'-*.json')))<num:time.sleep(10)
        check([child('rev_verify','physics',split),child('rev_verify','training',split)])
        check([child('rev_results',split)])
if __name__=='__main__':main()
