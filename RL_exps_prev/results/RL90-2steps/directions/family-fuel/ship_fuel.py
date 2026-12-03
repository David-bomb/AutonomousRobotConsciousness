"""Copy only the fixed research deliverable, cold-check it, and verify the final manifest."""
import subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    stages=[('delivery_fuel.py','manifest'),('delivery_fuel.py','export'),('cold_release.py',),('delivery_fuel.py','manifest'),('delivery_fuel.py','export'),('delivery_fuel.py','verify')]
    for script,*args in stages:subprocess.run([sys.executable,'-B','-u',str(HERE/script),*args],check=True)
if __name__=='__main__':main()
