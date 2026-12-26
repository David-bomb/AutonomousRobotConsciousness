"""Лежат ли оценки Q открытых полей в достижимом диапазоне награды?"""
import torch
from common import HERE, SEED, digest, event, read, save
from runtime import Navigator, Ride, bank, encode, tensors

@torch.no_grad()
def main():
    rows=[row for row in bank("train") if row["stage"]==1][:16]
    configs=("C95-001","C95-003","C95-005")
    files={cid:[HERE/"runs"/cid/"initial.pt",*[HERE/"runs"/cid/f"s1-n{n}/weights.pt" for n in (16,32,80)]]
           for cid in configs}
    reg=HERE/"q-range-registration.json"
    if reg.exists():
        raise FileExistsError(reg)
    weights={cid:{str(p.relative_to(HERE)):digest(p) for p in paths} for cid,paths in files.items()}
    save(reg,dict(id="C95-Q-RANGE",device="cuda:0",seed=SEED,weights=weights,
                  train_names=[r["name"] for r in rows],code=digest(HERE/"audit_q_range.py"),
                  bank=digest(HERE/"data/manifest.json"),matrix=digest(HERE/"matrix.json"),
                  scope="common 16 train reset snapshots. Count max Q above 1 and below 0, report range and greedy margin. No rides or updates."))
    event("C95-Q-RANGE","Регистрация диагностики Q","На тех же 16 учебных стартах сравнить исходную CNN и снимки после обучения на 16, 32 и 80 картах. Возможный недисконтированный возврат лежит в [0,1].",reg)
    states=tensors([encode(Ride(r).view()) for r in rows])
    model=Navigator().cuda().eval()
    diagnostics={}
    for cid,paths in files.items():
        entries=[]
        for path in paths:
            model.load_state_dict(torch.load(path,weights_only=True,map_location="cuda")["state"])
            q=model(*states)
            assert torch.isfinite(q).all()
            vals,indices=q.topk(2,dim=1)
            maxima=vals[:,0]
            margin=vals[:,0]-vals[:,1]
            entries.append(dict(weights=path.relative_to(HERE).as_posix(),above_one=int((maxima>1.).sum()),
                         below_zero=int((maxima<0.).sum()),max=float(maxima.max()),median=float(maxima.quantile(.5)),
                         median_margin=float(margin.quantile(.5)),values=maxima.tolist(),greedy=indices[:,0].tolist()))
        diagnostics[cid]=entries
    result=HERE/"q-range.json"
    save(result,dict(registration=digest(reg),diagnostics=diagnostics))
    final=[entries[-1]["above_one"] for entries in diagnostics.values()]
    event("C95-Q-RANGE","Диагностика Q завершена",
          f"После максимального размера оценка лучшего хода превысила 1 на {final[0]}, {final[1]} и {final[2]} стартах из 16 для C95-001, 003 и 005.",result)
    print(final)

if __name__=="__main__":
    main()
