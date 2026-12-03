"""Keep the historical-parent diagnostic and the independently rebuilt-parent run disjoint."""
import os
from backup import HERE as BASE

branch = os.environ.get("W9_REPRO_BRANCH","")
if branch not in ("","retrained-parent"):
    raise ValueError(f"Unknown W9 reproduction branch: {branch}")
RUN = BASE/branch if branch else BASE
