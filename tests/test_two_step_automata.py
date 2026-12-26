import unittest

from maze.environment import Environment
from maze.frontier_automaton import _arrive
from maze.interface import Move
from maze.levels import Level
from maze.pilot_automaton import Mode
from maze.planning_resources import TwoStepView, service_requirements
from maze.resource_automaton import service_order
from maze.two_step import TwoStepController


class TwoStepPlanningTests(unittest.TestCase):
    def test_budget_tracks_collisions_fuel_repair_and_restart(self):
        budgets = []

        class Recorder:
            def choose(self, view):
                budgets.append((view.fuel, view.health))
                return Move.EAST

        bot = TwoStepController(Recorder())
        env = Environment(Level.parse("clock\n5 2\nAR.F.B"))
        bot.choose(env.view)
        for move in (Move.EAST, Move.NORTH, Move.EAST, Move.EAST):
            bot.choose(env.step(move))
        self.assertEqual(budgets, [(5, 4), (4, 199), (3, 198), (2, 197), (100, 196)])
        self.assertEqual(env.view.health, 98)
        bot.choose(env.step(Move.NORTH))
        bot.choose(env.reset())
        self.assertEqual(budgets[-2:], [(99, 195), (5, 4)])

    def test_repair_projection_on_the_last_affordable_step(self):
        for old_budget in (1, 2, 3, 4, 199, 200):
            for length in (1, 2, 3, 4):
                expected = None
                if length <= old_budget:
                    initial_phase = old_budget % 2
                    arrival_phase = (initial_phase + length) % 2
                    expected = (6 - length, 200 - arrival_phase)
                self.assertEqual(_arrive("R", length, 6, old_budget, 2), expected)
        self.assertEqual(_arrive("B", 3, 3, 3, 2), (0, 0))
        self.assertIsNone(_arrive("F", 3, 3, 3, 2))

    def test_continuation_through_fuel_station_depends_on_repair_phase(self):
        # Мастерская, 100 ходов до заправки и ещё 100 до финиша.
        inf = float("inf")
        required = service_requirements(["R", "F"], [[0, 100], [100, 0]], [[inf, inf], [100, 100]])
        self.assertEqual(required, [[100, inf], [100, 100]])
        for phase, succeeds in ((0, True), (1, False)):
            after_fuel = _arrive("F", 100, 100, 200 - phase, 2)
            self.assertEqual(_arrive("B", 100, *after_fuel, 2) is not None, succeeds)

    def test_unknown_road_length_uses_its_arrival_phase_once(self):
        from maze.service_exit_paths import service_score

        # Пути в 1, 2 и 3 хода имеют вероятности 1/4, 1/4 и 1/2.
        # Только при чётном прибытии запас позволяет продолжить поездку.
        cumulative = [0, .25, .5, 1.]
        requirements = [[(1, 1.)], [(5, 1.)]]
        self.assertEqual(service_score(cumulative, 1, 3, 4, 4, requirements), .25)
        self.assertEqual(service_score(cumulative, 1, 3, 4, 3, requirements), .75)

    def test_value_of_repair_uses_arrival_phase(self):
        env = Environment(Level.parse("repair\n30 99\nARB"))
        for budget, expected in ((198, None), (197, Mode.REPAIR)):
            view = TwoStepView(**(vars(env.view) | {"health": budget}))
            demand = service_order(view, Mode.GOAL, service_offset=200)
            self.assertEqual(demand.mode if demand else None, expected)
