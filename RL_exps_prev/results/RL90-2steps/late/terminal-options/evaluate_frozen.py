"""Run complete matched held starts or the same frozen intervention on fixed late prefixes."""
import argparse,json,sys
from banks import HERE
from experiments import main as experiment

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['first','second','fit']);a=p.parse_args();n=json.loads((HERE/'freeze.json').read_bytes())['policy']
    sys.argv=['experiments.py',a.split,'final-causal' if a.split=='fit' else 'held-'+a.split,n,'--one'];experiment()
