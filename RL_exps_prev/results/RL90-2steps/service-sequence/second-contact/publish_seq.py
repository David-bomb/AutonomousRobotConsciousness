"""Install and checksum the registered bundle only under the assigned Diplom destination."""
import json
import shutil
import sys
from seq_banks import HERE,RUN,sha,put
def controls():
    primary=json.loads((HERE/"seal.json").read_bytes());fr=json.loads((HERE/"freeze.json").read_bytes())
    for k in ("short","short-fixed","long-pre","long-post"):
        entry=fr["arms"][k];z=dict(primary);z["weights"]=entry["file"]
        z["files"]={name:dig for name,dig in primary["files"].items() if name!=primary["weights"]}
        z["files"][entry["file"]]=entry["sha256"];put(HERE/(k+"-seal.json"),z)
def main():
    action=sys.argv[1];assert action in ("freeze","complete","controls")
    controls()
    if action=="controls":return
    dest=RUN/"service-sequence/second-contact";dest.mkdir(parents=True,exist_ok=True)
    fr=json.loads((HERE/"freeze.json").read_bytes())
    names={"seq_features.py","seq_policy.py","seal.json","freeze.json","bank-registration.json","training-extension.json",
           "selection-plan.json","selection-plan-v2.json","selection-plan-final.json","fit.json"}
    names.update(v["file"] for v in fr["arms"].values());names.update(k+"-seal.json" for k in ("short","short-fixed","long-pre","long-post"))
    if action=="complete":names.update(json.loads((HERE/"artifact-index.json").read_bytes())["files"]);names|={"artifact-index.json","submission.json"}
    for n in sorted(names):
        assert "/" not in n and "\\" not in n
        f=HERE/n;out=dest/n
        if not out.is_file():shutil.copyfile(f,out)
        assert sha(f)==sha(out),n
    for manifest in ["seal.json","short-seal.json","short-fixed-seal.json","long-pre-seal.json","long-post-seal.json"]:
        z=json.loads((dest/manifest).read_bytes());assert all(sha((dest/f).resolve())==h for f,h in z["files"].items())
    print("installed",len(names),sha(dest/"seal.json"),flush=True)
if __name__=="__main__":main()
