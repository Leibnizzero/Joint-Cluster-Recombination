"""Data contracts shared by inference and post-seal evaluation."""
from pathlib import Path
import csv, hashlib, json, os, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
if not __debug__:
    raise RuntimeError("Assertions must be enabled. Do not use -O.")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, obj):
    def cast(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(type(x))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(obj, default=cast, indent=2, ensure_ascii=False, allow_nan=False), "utf8")
    tmp.replace(path)


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])) if isinstance(records[0], dict) else csv.writer(f)
        if isinstance(w, csv.DictWriter):
            w.writeheader()
        w.writerows(records)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


CFG = read(ROOT / "configs/protocol.json")
TASK = CFG["tasks"]
ARMS = CFG["arms"]
STAGES = CFG["stages"]
BANKS = CFG["banks"]
METHODS = CFG["methods"]


def splits(task):
    a = load(DATA / "splits" / (task+".npz"))
    ids = a["ids"]
    t = TASK[task]
    assert set(a) == {"ids", "sid", "sy"} and len(set(ids)) == t["n"] == len(ids)
    assert len(set(a["sid"])) == len(a["sy"]) == t["ns"]
    assert not set(a["sid"]).intersection(ids)
    assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == t["id_hash"]
    return a


def features(task, directory, fresh=False):
    a = load(Path(directory)/(task+".npz"))
    s = splits(task)
    assert set(a)==set(s)|{"x","sx"}
    for n in s:
        assert np.array_equal(s[n],a[n]),(task,n)
    for n,ids in [("x","ids"),("sx","sid")]:
        x = a[n]
        assert x.shape == (len(s[ids]),768) and x.dtype==np.float64
        assert np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-6)
        if not fresh:
            assert hashlib.sha256(x.tobytes()).hexdigest()==TASK[task]["feature_hashes"][n], (task,n)
    return a


def predname(task, bank, arm, seed):
    return f"B{bank}_{task}_{arm}_{seed}.npz"


def seal(directory, meta):
    files = {p.relative_to(directory).as_posix():sha(p) for p in directory.rglob("*.npz")}
    if not files:
        raise RuntimeError("No predictions")
    save(directory/"sealed.json", {"metadata":meta,"files":files})


def checkseal(directory):
    info=read(directory/"sealed.json")
    found={p.relative_to(directory).as_posix():sha(p) for p in directory.rglob("*.npz")}
    if found!=info["files"] or not found:
        raise RuntimeError("Incomplete or changed predictions")
    return info["metadata"]


def verify():
    files = read(ROOT/"manifest.json")
    for n,h in files.items():
        if sha(ROOT/n)!=h:
            raise RuntimeError("Fingerprint mismatch: "+n)
    print(f"Verified {len(files)} distribution files.")
