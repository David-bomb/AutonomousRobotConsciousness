"""Registered run IDs only. All commands are executed from the laboratory root."""
import argparse
import time
import traceback

from runtime import HERE, evaluate, gpu_stats, initial, restore, start, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["N00","N01","N02","N03"])
    args = parser.parse_args()
    out = start(args.run)
    try:
        if args.run == "N00":
            initial(out)
        elif args.run == "N01":
            from geometry_fit import fit
            fit(out)
        elif args.run == "N02":
            evaluate(out, "geometry", restore(HERE / "runs/N01/geometry.pt"))
        else:
            from route_rl import fit
            fit(out)
        write(out, "run.jsonl", dict(status="finished", time=time.time(), **gpu_stats()))
    except BaseException:
        write(out, "run.jsonl", dict(status="failed", time=time.time(), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()

