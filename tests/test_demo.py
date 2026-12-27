"""Demo viewer: decision rules, degradations and the local web server."""
import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from demo.__main__ import make_server  # noqa: E402
from demo.core import CONDITIONS, PX, Demo, Policy, degrade, to_uint8  # noqa: E402
from lungdeg.data.degrade import HELD_OUT  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return Demo(n_cases=4, n_ref=40)


def test_policy_decisions():
    p = Policy(threshold=0.5, threshold_logit=0.0, refer_cutoff=-1.0)
    assert [p.decide(z) for z in (-3, -0.5, 0.5, 3)] == ["low_risk", "refer", "refer", "high_risk"]


def test_policy_refers_about_a_fifth_of_the_reference_set():
    rng = np.random.default_rng(0)
    y = np.arange(500) % 2
    z = rng.normal(0, 1, 500) + 2 * y
    p = Policy.fit(z, y)
    k = np.array([p.decide(v) for v in z])
    assert abs((k == "refer").mean() - 0.2) < 0.01
    assert ((k == "low_risk") & (y == 1)).sum() <= 0.05 * (y == 1).sum()


def test_conditions_use_the_project_operators(demo):
    x = demo.x[:1]
    assert torch.equal(degrade(x, "clean"), x)
    for name, op in HELD_OUT.items():
        assert torch.equal(degrade(x, name, seed=5), op(x, torch.Generator().manual_seed(5))), name


@pytest.mark.parametrize("args", [(99,), (-1,), (0, "nope"), (0, "custom", 99.0), (0, "custom", float("nan"))])
def test_bad_input_is_rejected(demo, args):
    with pytest.raises(ValueError):
        demo.analyze(*args)


def test_analyze_is_repeatable_and_clean_matches(demo):
    a, b = demo.analyze(1, "lowdose_60"), demo.analyze(1, "lowdose_60")
    assert a["shown"] == b["shown"]
    c = demo.analyze(1)
    assert c["shown"] == c["clean"] == a["clean"]


def test_blur_lowers_malignant_score(demo):
    r = demo.analyze(1, "custom", blur_mm=2.0)
    assert r["malignant"] and r["shown"]["score"] < r["clean"]["score"]


def test_missed_flag_only_for_malignant_low_risk(demo):
    for case in range(4):
        for cond in CONDITIONS:
            r = demo.analyze(case, cond)
            assert r["shown"]["missed"] == (r["malignant"] and r["shown"]["decision"] == "low_risk")


def test_image_window():
    assert list(to_uint8(torch.tensor([-2000.0, -1000.0, 400.0, 3000.0]))) == [0, 0, 255, 255]


def test_server(demo):
    server = make_server(demo, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert b"<canvas" in urlopen(base + "/").read()
        assert json.load(urlopen(base + "/api/info"))["conditions"] == list(CONDITIONS)
        r = json.load(urlopen(base + "/api/analyze?case=1&condition=thick_k3%2Blowdose_60"))
        assert len(r["volumes"]) == 2 and len(r["volumes"][0]) == 4 * -(-PX ** 3 // 3)
        for path, code in (("/api/analyze?case=99", 400), ("/../README.md", 404)):
            with pytest.raises(HTTPError) as e:
                urlopen(base + path)
            assert e.value.code == code
    finally:
        server.shutdown()
        server.server_close()
