"""Independent coordinate BFS for materialized world certificates, without importing the search."""

from collections import deque


DIR = ((0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1))


def cell(board, x, y):
    if 0 <= y < len(board) and 0 <= x < len(board[0]):
        return board[y][x]
    return "#"


def step(board, at, delta):
    x, y = at
    dx, dy = delta
    if "#" in (cell(board, x+dx, y+dy), cell(board, x+dx, y), cell(board, x, y+dy)):
        return None
    return (x+dx, y+dy)


def window(board, position):
    x, y = position
    return ["".join(cell(board, x+dx, y+dy) for dx in (-1, 0, 1)) for dy in (-1, 0, 1)]


def distances(board, start, forbidden=None):
    todo = deque([start])
    dist = {start: 0}
    while todo:
        here = todo.popleft()
        for delta in DIR:
            nxt = step(board, here, delta)
            if nxt is not None and nxt != forbidden and nxt not in dist:
                todo.append(nxt)
                dist[nxt] = dist[here] + 1
    return dist


def independent(observation, board, address):
    rows = observation["memory"]
    pos = tuple(observation["position"])
    goal = pos[0]+observation["dx"], pos[1]+observation["dy"]
    if len(board) != len(rows) or any(len(a) != len(b) or set(b) - set(".#BFR") for a, b in zip(rows, board)):
        raise ValueError("invalid full board")
    if window(board, pos) != observation["window"]:
        raise ValueError("inconsistent current window")
    for y, row in enumerate(rows):
        for x, visible in enumerate(row):
            true = board[y][x]
            if ((visible != "?" and true != visible) or (true in "FR" and true != visible)
                    or ((true == "B") != ((x, y) == goal))):
                raise ValueError("inconsistent public cell/site/goal")
    prior = observation["last_move"]
    moved = observation["moved"]
    if (prior is None) != (moved is None):
        raise ValueError("inconsistent previous command")
    if prior is not None:
        previous = (pos[0]-prior[0], pos[1]-prior[1]) if moved else pos
        arrived = step(board, previous, prior)
        if ((moved and arrived != pos) or (not moved and arrived is not None)
                or cell(board, *previous) == "#" or "?" in "".join(window(rows, previous))
                or window(rows, previous) != window(board, previous)):
            raise ValueError("inconsistent previous window or transition")
    from_here = distances(board, pos)
    readings = tuple(min((v for (x, y), v in from_here.items() if board[y][x] == ch), default=None) for ch in "FR")
    target = tuple(address)
    if pos == target:
        return readings, 0, 0
    dist = distances(board, target, forbidden=goal if target != goal else None)
    if pos not in dist:
        return readings, 0, None
    mask = 0
    for i, delta in enumerate(DIR):
        nxt = step(board, pos, delta)
        if nxt in dist and dist[nxt] == dist[pos] - 1:
            mask |= 1 << i
    if not mask:
        raise AssertionError("positive distance without a predecessor")
    return readings, mask, dist[pos]


def verify_pair(observation, address, mode, evidence):
    if not evidence["pair"]:
        return
    requested = (observation["fuel_distance"], observation["repair_distance"])
    masks = []
    boards = []
    for expected, board, stored in evidence["pair"]:
        readings, mask, distance = independent(observation, board, address)
        if (mask != expected or distance is None or distance == 0 or tuple(stored) != readings
                or (mode in ("both", "F") and readings[0] != requested[0])
                or (mode in ("both", "R") and readings[1] != requested[1])):
            raise AssertionError("failed whole-world certificate")
        masks.append(mask)
        boards.append(board)
    if masks[0] == masks[1] or boards[0] == boards[1] or ((masks[0] & masks[1] == 0) != (evidence["kind"] == "strong")):
        raise AssertionError("incorrect pair classification")
