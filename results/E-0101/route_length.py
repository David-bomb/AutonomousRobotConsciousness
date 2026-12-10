"""Длина выполнимого пути для награды. Политика не получает результаты поиска."""
from functools import lru_cache
from heapq import heappop, heappush

from maze.grid import destination, wave
from maze.interface import Move


@lru_cache(maxsize=4096)
def shortest_finish(level, limit, health_period):
    remaining = {point: d for point, d, _ in wave(level.grid, [level.goal])}
    direct = remaining.get(level.start)
    if direct is None or direct > limit:
        return None

    # A* с геометрической нижней границей. Для одной клетки более короткие
    # префиксы извлекаются первыми. Запасы сравнимы в одной фазе износа.
    queue = [(direct, 0, level.start, level.fuel, level.health)]
    stocks = {}
    edges = {}
    while queue:
        bound, steps, point, fuel, health = heappop(queue)
        phase = steps % health_period
        if remaining[point] <= min(fuel, health * health_period - phase):
            return bound
        seen = stocks.setdefault((point, phase), [])
        if any(f >= fuel and h >= health for f, h in seen):
            continue
        seen.append((fuel, health))
        if point not in edges:
            # Заблокированная команда расходует ход, но не обслуживает на месте.
            edges[point] = {destination(level.grid, point, move) for move in Move}
        arrival = steps + 1
        for target in edges[point]:
            next_point = point if target is None else target
            lower = arrival + remaining[next_point]
            if lower > limit:
                continue
            tile = "." if target is None else level.grid[target[1]][target[0]]
            next_fuel = 100 if tile == "F" else fuel - 1
            next_health = 100 if tile == "R" else health - int(arrival % health_period == 0)
            if tile == "B" or min(next_fuel, next_health) > 0:
                heappush(queue, (lower, arrival, next_point, next_fuel, next_health))
    return None
