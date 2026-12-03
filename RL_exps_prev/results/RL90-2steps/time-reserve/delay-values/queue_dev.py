"""Run the assigned development ablations serially per CPU lane."""
import argparse,sys,time
from banks_delay import HERE
import student_rides,phase_rides
def main():
    a=argparse.ArgumentParser();a.add_argument('bank');q=a.parse_args();bank=q.bank
    for scale in (['large','small'] if bank=='development-a' else ['large']):
        sys.argv=['student_rides.py',bank,'0','1','--scale',scale];student_rides.main()
    for prefix in ('ensemble','pair0'):
        while prefix.startswith('pair') and not (HERE/(prefix+'-dense.pt')).exists():time.sleep(3)
        sys.argv=['phase_rides.py',bank,prefix,'0','1'];phase_rides.main()
if __name__=='__main__':main()
