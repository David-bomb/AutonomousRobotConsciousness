"""Public entry point to the posterior-mixed contingent two-turn probe."""
if __package__:
    from .precise_controller import load, PreciseController, MODES
else:
    from precise_controller import load, PreciseController, MODES