"""Use the first freed numerical lane to finish independent primary checks."""
import json,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
def main():
    ids=json.loads((P/'terminal-scale.json').read_bytes())['ids']
    while not any(all((P/'terminal-full'/(k+'.json')).exists() for k in ids[j::2]) for j in (0,1)):time.sleep(6)
    subprocess.run([sys.executable,'-B','-u',str(P/'post_checks.py')],check=True)
if __name__=='__main__':main()
