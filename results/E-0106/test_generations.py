"""Faults on disposable local data, no training or inference."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from runtime106 import ROOT, ARCH, plan, load_original, freeze_queue, thaw_queue, SEED, digest
from generations import Store, parts, encode, pack, sha, bind
import torch

torch.set_num_threads(1)


def sample(i):
    return dict(net={"a":torch.tensor([float(i)])},adam={"avg":torch.tensor([.01*i])},
                rng={"cuda":torch.tensor([1,i],dtype=torch.uint8),"cpu":(42,i)},queue={"i":i,"weak":["m",str(i)]},
                history={"g":i},counters=dict(groups=i,commands=4*i,updates=2*i))


def batch(i):
    return pack(dict(group=i,wins=4,commands=i*4,updates=i*2,rides=[dict(commands="2",steps=1,
            status="SUCCESS",success=1)]*4))+b"\n"


def mutate(path, data):
    if not path.is_relative_to(ROOT/"test-copies"):
        raise ValueError(path)
    path.write_bytes(data)


class Recovery(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=ROOT/"test-copies")
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.store=self.open()
        self.store.commit(sample(0),b"",8)
        self.a=self.store.commit(sample(1),batch(1),8)

    def open(self):
        return Store(self.root,"test","pinned",[8,16])

    def restored(self,n,stop=None):
        calls=[]
        s=self.open()
        s.restore(lambda obj:calls.append(parts(obj)),stop)
        self.assertEqual(calls,[parts(sample(n))])
        return s

    def test_roundtrip_and_budget(self):
        self.restored(1)
        self.store.commit(sample(2),batch(2),8)
        self.store.commit(sample(3),batch(3),16)
        self.restored(3)
        self.restored(2,8)
        with self.assertRaises(ValueError):
            self.open().restore(self.fail,16)
        with self.assertRaises(ValueError):
            self.store.commit(sample(4),batch(4),8)

    def test_interrupted_and_resumed(self):
        for point in ["groups.jsonl","state.pt","receipt.json"]:
            with self.assertRaises(InterruptedError):
                self.store.commit(sample(2),batch(2),8,point)
            self.restored(1)
        with self.assertRaises(InterruptedError):
            self.store.commit(sample(2),batch(2),8,"COMMIT")
        self.restored(2)

    def test_partial_and_corrupt_ancestry(self):
        b=self.store.commit(sample(2),batch(2),8)
        self.store.commit(sample(3),batch(3),16)
        for part in ["state.pt","groups.jsonl","COMMIT","receipt.json"]:
            path=b.folder/part
            old=path.read_bytes()
            mutate(path,b"\0"*len(old))
            self.restored(1)
            mutate(path,old)
            self.restored(3)
        mutate(b.folder/"state.pt",(self.a.folder/"state.pt").read_bytes())
        valid=self.restored(1)
        valid.commit(sample(2),batch(2),8)
        self.restored(2)

    def test_component_tampering_with_valid_container(self):
        b=self.store.commit(sample(2),batch(2),8)
        for key in ["net","adam","rng","queue","history","counters"]:
            state=sample(2)
            state[key]=sample(1)[key]
            raw=encode(state)
            r=dict(b.receipt,file=sha(raw))
            mutate(b.folder/"state.pt",raw)
            mutate(b.folder/"receipt.json",pack(r))
            mutate(b.folder/"COMMIT",sha(pack(r)).encode())
            self.restored(1)
        with self.assertRaises(ValueError):
            Store(self.root,"other","pinned",[8,16]).restore(self.fail)
        with self.assertRaises(ValueError):
            Store(self.root,"test","pinned",[7,16]).restore(self.fail)
        with self.assertRaises(ValueError):
            Store(self.root,"test","different",[8,16]).restore(self.fail)

    def test_unproven_archives_and_actual_bit_error(self):
        # Do not import legacy pickle. Its bytes alone are insufficient evidence.
        old=self.root/"old"
        old.mkdir()
        with zipfile.ZipFile(ARCH/"pre106.zip") as archive:
            proof=json.loads(archive.read("results/E-0105/audit-20261217/faults-v2.json"))["one_bit"]
            original=archive.read(str(Path(MAN_M1).parent.parent/"state.pt").replace("\\","/"))
        self.assertEqual(sha(original),proof["control"])
        bad=bytearray(original)
        bad[proof["offset"]]^=1
        self.assertEqual(sha(bad),proof["copy"])
        for blob in (original,bad):
            mutate(old/"state.pt",blob)
            with self.assertRaises(ValueError):
                Store(old,"m1","legacy",[1024]).restore(self.fail)
        fake=self.store.commit(sample(2),batch(2),8)
        mutate(fake.folder/"state.pt",bad)
        self.restored(1)

    def test_real_queue_from_b12_and_archived_draws(self):
        original=load_original()
        scheduler=original.schedule(original.pools,SEED)
        scheduler.begin_block(plan(65536))
        with zipfile.ZipFile(ARCH/"pre106.zip") as z:
            prefix=z.read("results/E-0103/runs/grpo-g4-grpo-s95002-family-fixed/groups.jsonl").splitlines()
        for i in range(10):
            entry=json.loads(prefix[i])
            self.assertEqual(scheduler.next(),(entry["task"],entry["kind"]))
            if entry["wins"]<4:
                scheduler.weak.add(entry["task"])
            if i==4:
                buf=encode(freeze_queue(scheduler))
                q=torch.load(io.BytesIO(buf),map_location="cpu",weights_only=True)
                scheduler=thaw_queue(original.schedule,original.pools,q)


MAN_M1="results/E-0103/runs/grpo-g4-axisstart49-east128-0-s95002-elite-transfer/1024/weights.pt"
if __name__=="__main__":
    (ROOT/"test-copies").mkdir(exist_ok=True)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Recovery)
    outcome=unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(1)
    bind(ROOT/"checks"/("ok-"+digest(ROOT/"generations.py")[:12]+".json"),
         dict(tests=outcome.testsRun,success=True,code={p:digest(ROOT/p) for p in
           ("generations.py","test_generations.py","runtime106.py")}))
