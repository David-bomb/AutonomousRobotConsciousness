"""Совместимая точка входа для старых снимков расписания и действующей очереди."""
from long_achieved_study import OUT, PairedDistanceSchedule, check, main, probe, register


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:]:
        raise SystemExit("Expected --check or no arguments")
    else:
        from admit_service_and_goal_studies import execute, requested
        if requested():
            execute()
        else:
            main()
