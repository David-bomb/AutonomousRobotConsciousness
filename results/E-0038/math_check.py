"""Exact enumeration of edge-labelled spanning trees on small multigraphs."""
from collections import Counter, deque
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from exits import currents


def enumeration(n, edges, source, target):
    counts = Counter()
    total = 0
    for selected in combinations(range(len(edges)), n-1):
        adj = [[] for _ in range(n)]
        for i in selected:
            a,b = edges[i]
            adj[a].append((b,i))
            adj[b].append((a,i))
        first = {source: -1}
        todo = deque([source])
        while todo:
            node = todo.popleft()
            for dest, edge in adj[node]:
                if dest not in first:
                    first[dest] = edge if node == source else first[node]
                    todo.append(dest)
        if len(first)==n:
            total += 1
            counts[first[target]] += 1
    return total, np.array([counts[i] / total for i in range(len(edges))])


cases = [
    (3, [(0,1),(0,1),(1,2),(0,2)]),
    (4, [(0,1),(1,2),(0,3),(2,3),(2,3),(1,3)]),
    (4, [(0,1),(0,1),(1,1),(1,2),(2,3)]),
    (5, [(0,1),(1,2),(2,3),(3,4),(0,3),(3,1),(1,4),(2,4)]),
]
records = []
for n,edges in cases:
    a,b = np.array(edges).T
    for s in range(n):
        for t in range(n):
            if s==t:
                continue
            count, exact = enumeration(n,edges,s,t)
            actual = currents(n,a,b,s,t)
            error = float(np.abs(exact-actual).max())
            records.append(dict(n=n,edges=edges,source=s,target=t,trees=count,exact=exact.tolist(),error=error))
            if error>1e-8:
                raise ValueError(records[-1])
out = Path(__file__).with_name("math-check.json")
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps(dict(comparisons=len(records),max_error=max(r["error"] for r in records),
                               records=records),indent=2),encoding="utf-8")
