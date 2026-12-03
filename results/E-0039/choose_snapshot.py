from common import HERE,RUNS,read,save,sha


def main():
    phases=("P04a","P04b","P04c")
    scores=[read(RUNS/p/"summary.json") for p in phases]
    win=max(range(3),key=lambda i:(scores[i]["success"],-scores[i]["common_success_steps"],-i))
    phase=phases[win]
    meta=read(RUNS/phase/"manifest.json")
    source=HERE/meta["source"]
    if sha(source)!=meta["weights"]:
        raise ValueError("Selected weights differ")
    data=dict(phase=phase,weights=meta["source"],sha256=meta["weights"],score=scores[win]["success"],
              all_scores={p:s["success"] for p,s in zip(phases,scores)})
    out=HERE/"selection.json"
    if out.exists() and read(out)!=data:
        raise RuntimeError("Prior selection differs")
    save(out,data)
    print(data)


if __name__=="__main__":
    main()
