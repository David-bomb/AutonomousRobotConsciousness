"""Install the sealed entry and then the complete verified contact experiment in its assigned folder."""
import json
import shutil
import sys
from contact_banks import HERE,RUN,sha
def main():
    mode=sys.argv[1];assert mode in ("freeze","complete")
    target=RUN/"contact/contact-values";target.mkdir(parents=True,exist_ok=True)
    names={"contact_policy.py","frozen.pt","seal.json","freeze.json","pick-plan.json","fit-report.json","bank-registration.json","exclusion-audit.json"}
    if mode=="complete":
        idx=json.loads((HERE/"artifact-index.json").read_bytes());names|=set(idx["files"])|set(idx["archives"])
        names|={"artifact-index.json","submission.json"}
    for n in sorted(names):
        assert "/" not in n and "\\" not in n
        src=HERE/n;out=target/n
        if not out.is_file():shutil.copyfile(src,out)
        assert sha(src)==sha(out),n
    print("installed verified files",len(names),sha(target/"seal.json"),flush=True)
if __name__=="__main__":main()
