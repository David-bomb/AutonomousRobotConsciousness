"""Совместимая точка входа для старого координатора и исходного исследования дальности."""
from long_achieved_preparation_study import ARMS, ONLINE, OUT, check, load, main, register, sample


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    elif sys.argv[1:]==["--check"]: check()
    elif sys.argv[1:]: raise SystemExit("Expected --register, --check or no arguments")
    else:
        from queue_upgrade import armed,handoff
        if armed(): handoff()
        else: main()
