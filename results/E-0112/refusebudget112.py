"""M-41. Minimal replay of the exact old acceptance clause on two already signed optimizer traces."""
from scope112 import *
import cutlist112
import ast
OLD=X/'matchedlate112.py'
ENTRY=Path(__file__);BASE=X/'checks/old-draw-gate'/digest(ENTRY)[:10]
def gate():
    require(digest(OLD)=='488fca99588fd786f7d2b09177280315e4e312e19a57f239d6539eab01756cdc','different script')
    body=ast.parse(OLD.read_bytes())
    f,=[v for v in body.body if isinstance(v,ast.FunctionDef)and v.name=='produce']
    loop,=[u for u in ast.walk(f)if isinstance(u,ast.For)and isinstance(u.target,ast.Name)and u.target.id=='token']
    require(ast.literal_eval(loop.iter)==('updates','draws','groups'),'other gate')
    return compile(ast.Module(body=[loop],type_ignores=[]),str(OLD),'exec'),ast.unparse(loop)
def run():
    old,source=gate()
    root=X/'checks/returns-origin'/digest(X/'origin112.py')[:10]
    require(digest(root/'registration.json')==read(root/'verified.json')['registration'],'origin')
    outcomes={};signatures={}
    for side in ('R48','W48'):
        f=root/side/'verified.json';q=read(f);m=q['data']['N49']
        require(q['registration']==digest(root/'registration.json')and m['end']['draws']==16*m['track']['16']['rows'],'N49')
        signatures[side]=digest(f);outcomes[side]=m['end']
    def test(second):
        context={'require':require,'actual':[dict(end=outcomes['R48'])],'res':[dict(end=outcomes[second])]}
        try:exec(old,context)
        except ValueError as ex:return str(ex)
        return 'accepted'
    require(test('R48')=='accepted' and test('W48')=='not equal draws','failed to isolate draw check')
    source_a=read(X/'fresh-panels/A47/verified.json')['detail']['rows']
    source_b=read(X/'checks/shapes'/digest(X/'shape112.py')[:10]/'A47/verified.json')['report']['16']['rows']
    print(name(BASE),save(BASE/'verified.json',dict(entry=digest(ENTRY),original=digest(OLD),code=source,files=signatures,
         saved=outcomes,same_label=test('R48'),different_labels=test('W48'),calculated_A47=[16*source_a,16*source_b],
         scope='Old validation rejects differing full row counts. No assertion about a particular downstream training run.')),outcomes,test('W48'))
if __name__=='__main__':run()
