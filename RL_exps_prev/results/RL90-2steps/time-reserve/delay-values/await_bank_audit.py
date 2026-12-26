"""Start the independent physical replay once all atomically committed normal starts exist."""
import argparse,time
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('bank',choices=('first','second'));args=ap.parse_args();root=Path(__file__).resolve().parent/('runs-student-'+args.bank)
    while len(list(root.glob('*.json')))<100:time.sleep(3)
    from verify_physics import audit
    audit(args.bank);print('physically replayed',args.bank,flush=True)
if __name__=='__main__':main()
