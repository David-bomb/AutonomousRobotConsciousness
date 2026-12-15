"""Independent, complete-grid reference for sensor readings and address first-move masks."""
from collections import deque

OFF=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def points(board, kinds):
    return [(x,y) for y,row in enumerate(board) for x,k in enumerate(row) if k in kinds]
def neighbors(board, p):
    x,y=p
    for i,(dx,dy) in enumerate(OFF):
        u,v=x+dx,y+dy
        if not (0<=v<len(board) and 0<=u<len(board[0])):
            continue
        if "#" in (board[v][u],board[y][u],board[v][x]):
            continue
        yield i,(u,v)
def distances(board, starts, forbidden=None):
    seen={p:0 for p in starts if p!=forbidden}
    queue=deque(seen)
    while queue:
        p=queue.popleft()
        for _,q in neighbors(board,p):
            if q!=forbidden and q not in seen:
                seen[q]=seen[p]+1
                queue.append(q)
    return seen
def sensors(board,p):
    d=distances(board,[p])
    return tuple(min((d[s] for s in points(board,k) if s in d),default=None) for k in "FR")
def address(board,p,t):
    b,=points(board,"B")
    d=distances(board,[t],forbidden=None if t==b else b)
    if p not in d or p==t:
        return d.get(p),0
    return d[p],sum(1<<i for i,q in neighbors(board,p) if d.get(q)==d[p]-1)
def require_board(board):
    assert board and board[0] and len(set(map(len,board)))==1
    assert len(points(board,"B"))==1 and all(set(row)<=set(".#BFR") for row in board)
def memory(board,p,previous=None):
    x,y=p
    known=[list("".join(c if c in "FR" else "?" for c in r)) for r in board]
    for u,v in set([p,previous or p]):
        for j in range(max(0,v-1),min(len(board),v+2)):
            for i in range(max(0,u-1),min(len(board[0]),u+2)):
                known[j][i]=board[j][i]
    return tuple("".join(row) for row in known)

