"""Install this experiment only, verify canonical inference, then seal the receipts."""
import json,shutil,subprocess,sys
from pathlib import Path
from analysis_support import HERE,checksum
from runtime import ROOT,save
from check_transfer import main as check_transfer
def install_file(src,dst,expected=None):
    expected=expected or checksum(src)
    if dst.exists() and dst.stat().st_size==src.stat().st_size and checksum(dst)==expected:return
    temporary=dst.with_name(dst.name+'.fuelreturn-install')
    with src.open('rb') as a,temporary.open('wb') as b:shutil.copyfileobj(a,b,1024*1024)
    if checksum(temporary)!=expected:raise IOError(str(temporary))
    temporary.replace(dst)
def main():
    stage=HERE/'export';dest=(ROOT/'results/RL90-2steps/fuelreturn').resolve()
    if dest!=Path('C:/Users/David/University/Diplom/results/RL90-2steps/fuelreturn').resolve():raise ValueError(dest)
    manifest=json.loads((stage/'catalog.json').read_bytes());names=[*manifest['files'],'catalog.json']
    if any(Path(n).name!=n for n in names):raise ValueError('Unexpected subdirectory in manifest')
    dest.mkdir(exist_ok=True,parents=True)
    for name in names:
        if name!='catalog.json':assert checksum(stage/name)==manifest['files'][name]['sha256']
        install_file(stage/name,dest/name,manifest['files'][name]['sha256'] if name!='catalog.json' else None)
    subprocess.run([sys.executable,'-B',str(dest/'reproduce.py'),'dev','--single','--workers','1',
                    '--output',str(HERE/'canonical-replay.json')],check=True)
    check_transfer()
    for name in ('canonical-replay.json','deployment-check.json'):
        install_file(HERE/name,stage/name);install_file(HERE/name,dest/name)
        manifest['files'][name]=dict(bytes=(dest/name).stat().st_size,sha256=checksum(dest/name))
    save(stage/'catalog.json',manifest);install_file(stage/'catalog.json',dest/'catalog.json')
    for name,entry in manifest['files'].items():assert checksum(dest/name)==entry['sha256']
    print('Verified installed files',len(manifest['files']),'catalog',checksum(dest/'catalog.json'))
if __name__=='__main__':main()
