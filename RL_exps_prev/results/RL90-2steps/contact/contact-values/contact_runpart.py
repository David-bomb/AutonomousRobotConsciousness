"""Split an unchanged physical evaluation by map index. Each episode still starts in its own Environment."""
import sys
import torch
import contact_trials
from contact_banks import rows
if __name__=="__main__":
    split=sys.argv[1];index=int(sys.argv[2]);parts=int(sys.argv[3]);assert 0<=index<parts
    bank=rows(split)[index::parts];contact_trials.rows=lambda key:bank if key==split else rows(key)
    torch.set_num_threads(1);contact_trials.run(split)
