from collections import Counter
import importlib,sys
import numpy as np
from common import HERE,SURVEY,read,write,restore,sha
from search import strict,walks

def main():
    # Import the published reference's ordinary Python entry in an isolated verification process.
    sys.path.insert(0,str(SURVEY));original=importlib.import_module('fuel_walk_policy').walks
    survey=read(HERE/'survey-first148.json');archive={};counts=Counter()
    for i,r in enumerate(survey['rows']):
        name=r['name']
        if name not in archive:archive[name]={z['step']:z for z in read(HERE/'train'/(name+'.json'))['states']}
        z=archive[name][r['step']];v=restore(z['view']);prev=tuple(z['previous'])
        g,path=strict(v,prev,survey['cap'],survey['quota']);m=walks(v,prev)
        assert np.array_equal(g,np.asarray(r['features'])) and np.array_equal(m,np.asarray(r['walks']))
        assert path==tuple(map(tuple,r['witness']));counts['final_binary_matches_pilot']+=1
        if i%70==0 or set(r['base'])!=set(r['strict']):
            assert np.array_equal(m,original(v,prev));counts['published_python_entry_matches']+=1
    write(HERE/'recheck.json',dict(counts=counts,original_python=sha(SURVEY/'fuel_walk_policy.py'),native=sha(SURVEY/'fuel_walks.dll'),
          strict_binary=sha(HERE/'joint.dll')));print('recheck',counts,flush=True)
if __name__=='__main__':main()
