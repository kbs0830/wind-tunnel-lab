"""A 組：有精確解的檢查。標準照 docs/criteria.md，不可放寬。"""
import json
from pathlib import Path

from wtl.exact import couette, order, poiseuille, taylor_green

OUT = Path(__file__).resolve().parents[1] / "results"


def save(name, d):
    (OUT / f"exact_{name}.json").write_text(json.dumps(d, indent=1), encoding="utf-8")


def test_a1_poiseuille():
    e = poiseuille()
    save("a1_poiseuille", {"H": 32, "rel_L2": e})
    assert e <= 1e-3


def test_a2_taylor_green():
    ns = [32, 64, 128]
    e = [taylor_green(n) for n in ns]
    save("a2_taylor_green", {"N": ns, "rel_L2": e, "order": order(e)})
    assert min(order(e)) >= 1.8 and e[-1] <= 5e-3


def test_a3_couette():
    rs = [10, 20, 40]
    r = [couette(x) for x in rs]
    e, t = [a for a, _ in r], [b for _, b in r]
    save("a3_couette", {"R1": rs, "rel_L2": e, "order": order(e), "torque_err": t})
    assert min(order(e)) >= 1.7 and e[-1] <= 5e-3 and t[-1] <= 1e-2
