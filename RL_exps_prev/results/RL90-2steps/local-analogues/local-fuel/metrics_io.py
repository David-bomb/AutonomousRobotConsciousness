"""Retain the frozen calculation and convert its NumPy scalars to JSON scalars."""
import json,sys
import numpy as np
import measure
from common import write
def save(p,value):
    def scalar(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    write(p,json.loads(json.dumps(value,default=scalar,allow_nan=False)))
if __name__=="__main__":
    measure.write=save
    if sys.argv[1]=="select":measure.select()
    elif sys.argv[1]=="validate":measure.validate()
    else:raise ValueError("Use select or validate")
