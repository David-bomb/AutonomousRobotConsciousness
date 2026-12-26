import unittest
from dataclasses import fields, replace

import numpy as np
from maze.environment import Environment
from maze.grid import destination
from maze.levels import Level
from policy import BlindView, Fields, INITIAL, MOVES, Policy


def world(*grid):
    return Environment(Level.parse("\n".join(["probe", "100 100", *grid])))


class ObservationTests(unittest.TestCase):
    def test_resource_invariance(self):
        env = world("A..B", ".FR.")
        original = env.view
        fields_allowed = {"memory", "window", "position", "dx", "dy", "fuel_distance",
                          "repair_distance", "last_move", "moved"}
        self.assertEqual({f.name for f in fields(BlindView)}, fields_allowed)
        p, q = Policy(INITIAL), Policy(INITIAL)
        for _ in range(3):
            a = BlindView.observe(original)
            b = BlindView.observe(replace(original, fuel=1, health=2))
            self.assertEqual(a, b)
            move = p.choose(a)
            self.assertEqual(move, q.choose(b))
            if env.status.name != "RUNNING":
                break
            original = env.step(move)
        with self.assertRaises(TypeError):
            p.choose(original)

    def test_station_cardinality(self):
        for middle in ["", "FFF", "RRRR", "FR" * 13]:
            env = world("A." + middle + ".B")
            agent = Policy(INITIAL)
            while env.status.name == "RUNNING":
                env.step(agent.choose(BlindView.observe(env.view)))
            self.assertEqual(env.status.name, "SUCCESS")

    def test_none_for_unreachable_and_legal_moves_on_edges(self):
        env = world("AF..B", "#####", "R....")
        view = BlindView.observe(env.view)
        self.assertIsNone(view.repair_distance)
        self.assertIsNotNone(destination(env.level.grid, view.position, Policy(INITIAL).choose(view)))
        # Отдельный случай — физически изолированный старт с двумя отсутствующими датчиками.
        env = world("A#B", "###", "F#R")
        self.assertIn(Policy(INITIAL).choose(BlindView.observe(env.view)), MOVES)

    def test_known_paths_match_shared_physics(self):
        from maze.grid import wave
        env = world("A..#F", ".#...", "...RB")
        for point, _, _ in wave(env.level.grid, [env.level.start]):
            env.position = point
            view = replace(BlindView.observe(env._observe()), memory=env.level.grid)
            f = Fields(view)
            idx = point[1] * f.w + point[0]
            true = {p: d for p, d, _ in wave(env.level.grid, [point])}
            for k, symbol in enumerate("BFR"):
                target = min(d for (x, y), d in true.items() if env.level.grid[y][x] == symbol)
                self.assertEqual(f.known[k][idx], target)
            valid = {i for i, _ in f.neighbors(view)}
            self.assertEqual(valid, {i for i, m in enumerate(MOVES) if destination(env.level.grid, point, m)})


if __name__ == "__main__":
    unittest.main()
