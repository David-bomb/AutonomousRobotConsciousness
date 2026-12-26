"""Regression checks for the old and new health clocks. Run from the Diplom root."""
import unittest

from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level


def episode(layout="A..R.B", fuel=12, health=3, period=2):
    level = Level.parse(f"clock\n{fuel} {health}\n{layout}")
    return Environment(level, health_period=period)


class ClockTests(unittest.TestCase):
    def test_blocked_moves_and_reset(self):
        env = episode()
        for step, expected in enumerate([3, 2, 2, 1, 1, 0], 1):
            env.step(Move.NORTH)
            self.assertEqual((env.steps, env.fuel, env.health), (step, 12 - step, expected))
        self.assertEqual(env.status, Status.BROKEN)
        env.reset()
        self.assertEqual((env.steps, env.health, env.step(Move.NORTH).health), (0, 3, 3))

    def test_repair_on_odd_step_keeps_episode_clock(self):
        env = episode(layout="AR...B", health=1)
        self.assertEqual(env.step(Move.EAST).health, 100)
        self.assertEqual(env.step(Move.NORTH).health, 99)
        self.assertEqual(env.repairs, 1)

    def test_repair_on_depletion_step_and_terminal_priority(self):
        env = episode(layout="A.RFB", fuel=3, health=1)
        for move in [Move.EAST] * 4:
            env.step(move)
        self.assertEqual((env.status, env.repairs, env.refuels, env.health), (Status.SUCCESS, 1, 1, 99))
        env = episode(layout="A.B", fuel=2, health=1)
        env.step(Move.EAST)
        env.step(Move.EAST)
        self.assertEqual((env.status, env.health, env.fuel), (Status.SUCCESS, 0, 0))

    def test_default_two_steps_and_explicit_classic_rule(self):
        classic = episode(period=1)
        env = Environment(classic.level)
        self.assertEqual(classic.view, env.view)
        for expected in [(2, 3), (1, 2)]:
            self.assertEqual((classic.step(Move.EAST).health, env.step(Move.EAST).health), expected)


if __name__ == "__main__":
    unittest.main()
