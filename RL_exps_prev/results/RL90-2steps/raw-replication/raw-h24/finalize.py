import subprocess,sys,time
from common_run import *
while not (P/'single-results.json').exists():time.sleep(8)
for script,args in [('audit',[]),('report',[]),('release',['manifest'])]:
    subprocess.run([sys.executable,'-B','-u',str(P/(script+'.py')),*args],check=True)
print('ready for approved export',flush=True)
