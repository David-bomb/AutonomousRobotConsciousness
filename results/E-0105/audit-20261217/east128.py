"""Алгебраическая проверка east128 на CPU из сохранённых тензоров и коэффициентов.
Без подбора коэффициентов, обучения, симулятора и прогона на картах.
"""
from evidence import D, F, W, checked, digest, publish, read
import torch
import numpy as np
from torch.nn.functional import linear

torch.set_num_threads(1)


def model(k):
    path = checked(D/W[k]["path"], W[k]["sha256"])
    return torch.load(path, weights_only=True, map_location="cpu")["state"]


def logits(weights, x):
    hidden = torch.relu(linear(x,weights["head.0.weight"],weights["head.0.bias"]))
    return linear(hidden,weights["head.2.weight"],weights["head.2.bias"])


def differences(a,b):
    assert set(a) == set(b)
    return {k:dict(n=int((a[k]!=b[k]).sum()), max_abs=float((a[k]-b[k]).abs().max()))
            for k in a if not torch.equal(a[k],b[k])}


def check():
    root = F/"axisstart49"
    spec = read(checked(root/"registration.json", W["E50"]["reference_sha"]))
    for filename in ["service_linear48.py", "service_startdelta49.py"]:
        checked(F/filename,spec["code"][filename])
    checked(F/"service_axisstart49.py",spec["driver"])
    assert spec["weights"] == W["RN49"]["sha256"] and spec["teacher"] == W["U46"]["sha256"]
    screen = read(root/"screening.json")
    assert screen["registration"] == W["E50"]["reference_sha"]
    assert screen["distinct"]["east128"] == ["east",128] and spec["denom"] == 128
    d = torch.tensor(screen["coefficients"], dtype=torch.float32)
    cols = spec["columns_prepare"]
    assert d.shape == (71,4) and cols == list(range(544,615))
    assert torch.equal(d[:,:2],-d[:,2:]) and spec["groups"]["east"] == [1]

    # Используем только сохранённые векторы на входе полносвязного слоя.
    cache = F/"post176/eachnativefull"
    data = read(checked(cache/"result.json",spec["baseline"]))
    parent = read(checked(cache/"registration.json",data["registration"]))
    assert parent["actor"] == spec["weights"] and parent["train"] == spec["train"]
    views = []
    for num in range(0,960,20):
        file = f"{num:04}.npz"
        with np.load(checked(cache/file,data["files"][file]),allow_pickle=False) as z:
            starts = z["step"] == 0
            assert np.array_equal(z["index"][starts],np.arange(num,num+20))
            views.append(torch.from_numpy(z["head"][starts]))
    x = torch.cat(views)
    idx = torch.arange(len(x))%5 != 0
    assert int(idx.sum()) == 768 and (x[:,623] == 1).all()
    actor, teacher, target = model("RN49"), model("U46"), model("E50")
    assert list(differences(actor,teacher)) == ["head.0.weight"]
    q, t = logits(actor,x), logits(teacher,x)
    different = q.argmax(1)!=t.argmax(1)
    mismatch = [int(different[i].sum()) for i in [idx,~idx]]
    recorded = read(root/"check.json")["teacher"]
    assert mismatch == [recorded[key]["different"] for key in ["fit","unused"]]
    # Проверяем уравнение для уже сохранённой поправки, ничего не решаем заново.
    y = (t-q)[idx]
    y = y-y.mean(1,keepdim=True)
    b = .5*(y[:,1]-y[:,3]).double()
    a = x[idx][:,cols].double()
    coef = d[:,1].double()
    residual = a.T@(a@coef-b)+spec["ridge"]*coef
    relative = float(torch.linalg.vector_norm(residual)/torch.linalg.vector_norm(a.T@b))
    # Операции collapse, synth и install над копией весов RN49.
    clone = {k:v.clone() for k,v in actor.items()}
    w, bias, final, out = [clone["head."+k] for k in ["0.weight","0.bias","2.weight","2.bias"]]
    units = spec["units"]
    keep, spare = units[:8],units[8:]
    outgoing = final[:,units].double()
    w[keep] = (outgoing@w[units].double()).float()
    bias[keep] = (outgoing@bias[units].double()+4.).float()
    w[spare] = 0.
    bias[spare] = 0.
    final[:,units] = 0.
    final[:,keep] = torch.eye(8)
    out -= 4.
    fold = torch.load(root/"fold/0/weights.pt",weights_only=True,map_location="cpu")["state"]
    fold_diff = differences(clone,fold)
    unit = spare[1]
    w[unit,cols] = d[:,1]
    bound = 1+d[:,1].abs().sum()
    w[unit,623] = bound
    bias[unit] = -bound
    final[1,unit] = 1.
    final[3,unit] = -1.
    return dict(actor=spec["weights"], teacher=spec["teacher"], target=W["E50"]["sha256"],
                saved_coefficients=digest(root/"screening.json"), fit=768, unused=192,
                teacher_different=mismatch, normal_equation_relative_residual=relative,
                fold_diff=fold_diff, unit=unit, cpu_bound=float(bound), saved_bound=float(target["head.0.weight"][unit,623]),
                east128_diff=differences(clone,target))


if __name__ == "__main__":
    with torch.inference_mode():
        report=check()
    print(report)
    assert not torch.cuda.is_initialized()
    publish("east128.json",report,__file__)
