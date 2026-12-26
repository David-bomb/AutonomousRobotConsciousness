"""Small independent integer oracle for conditional spanning trees with labelled parallel edges."""
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import combinations
from math import prod


def connected(n,edges):
    adj=[[] for _ in range(n)]
    for u,v,_ in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen={0}
    stack=[0]
    while stack:
        for nxt in adj[stack.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen)==n


def enumerate_trees(n,edges,required=(),forbidden=()):
    required=set(required)
    forbidden=set(forbidden)
    for ids in combinations(range(len(edges)),n-1):
        chosen=set(ids)
        if required<=chosen and chosen.isdisjoint(forbidden):
            part=[edges[i] for i in ids]
            if connected(n,part):
                yield ids,prod(e[2] for e in part)


def determinant(a):
    a=[[Fraction(x) for x in row] for row in a]
    value=Fraction(1)
    for i in range(len(a)):
        pivot=next((j for j in range(i,len(a)) if a[j][i]),None)
        if pivot is None:
            return 0
        if pivot!=i:
            a[i],a[pivot]=a[pivot],a[i]
            value=-value
        diag=a[i][i]
        value*=diag
        for j in range(i+1,len(a)):
            ratio=a[j][i]/diag
            for k in range(i,len(a)):
                a[j][k]-=ratio*a[i][k]
    assert value.denominator==1
    return int(value)


def cofactor(n,edges,required=(),forbidden=()):
    required=set(required)
    forbidden=set(forbidden)
    if required & forbidden:
        return 0
    roots=list(range(n))
    for key in required:
        u,v,_=edges[key]
        a,b=roots[u],roots[v]
        if a==b:
            return 0
        roots=[a if k==b else k for k in roots]
    labels={k:i for i,k in enumerate(sorted(set(roots)))}
    d=len(labels)
    matrix=[[0]*d for _ in range(d)]
    for i,(u,v,c) in enumerate(edges):
        a,b=labels[roots[u]],labels[roots[v]]
        if i not in forbidden and a!=b:
            matrix[a][a]+=c
            matrix[b][b]+=c
            matrix[a][b]-=c
            matrix[b][a]-=c
    return prod(edges[i][2] for i in required)*determinant([r[:-1] for r in matrix[:-1]])


def first_on_path(n,edges,ids,source,target):
    if source==target:
        return None,0
    adj=defaultdict(list)
    for i in ids:
        u,v,_=edges[i]
        # A distinct midpoint node represents each original physical corridor.
        mid=n+i
        for x,y in ((u,mid),(mid,v)):
            adj[x].append(y)
            adj[y].append(x)
    if source not in adj or target not in adj:
        return None,None
    todo=deque([(source,None,0)])
    seen={source}
    while todo:
        cur,first,depth=todo.popleft()
        if cur==target:
            return first,depth
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                todo.append((nxt,nxt if first is None else first,depth+1))
    return None,None


def path_distribution(n,edges,required,forbidden,source,target):
    counts=Counter()
    for ids,w in enumerate_trees(n,edges,required,forbidden):
        counts[first_on_path(n,edges,ids,source,target)]+=w
    return dict(counts)
