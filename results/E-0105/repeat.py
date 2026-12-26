"""Repeat E-0105 in a fresh directory, or resume a named copy. Never replace A or B."""
import argparse
import re
from pathlib import Path
import subprocess
import sys

from cuda_profile import HERE


def label_for(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", name):
        raise ValueError("Use lowercase letters, digits, hyphens and underscores")
    label = "repeat-" + name
    if (HERE / label).resolve().parent != HERE:
        raise ValueError("Unexpected output directory")
    return label


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    options = cli.add_mutually_exclusive_group()
    options.add_argument("--resume",action="store_true")
    options.add_argument("--check-only",action="store_true")
    args = cli.parse_args()
    label = label_for(args.name)
    if not (HERE/"verified.json").is_file():
        raise ValueError("Complete the reference comparison first")
    if args.check_only:
        from verify import verify
        verify(label,12)
        return
    from train import run
    run(label,args.resume,False)
    subprocess.run([sys.executable,"-B","-u","-X","utf8",str(Path(__file__)),args.name,
                    "--check-only"],check=True)


if __name__=="__main__":
    main()
