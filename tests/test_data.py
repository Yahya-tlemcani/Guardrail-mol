from itertools import combinations

from guardrail_mol.data import clean, smoke_smiles, split
from guardrail_mol.data.graphs import EDGE_DIM, NODE_DIM, graph
from guardrail_mol.oracle import Oracle


def test_clean_and_roundtrip():
    oracle = Oracle()
    rows, _ = clean(["CCO", "OCC", "not-a-molecule", ""], oracle)
    assert [row.smiles for row in rows] == ["CCO"]
    assert rows[0].selfies == "[C][C][O]"
    assert oracle.calls == 3
    assert oracle("invalid") is None
    assert oracle.calls == 4


def test_scaffold_disjoint_and_deterministic():
    rows, _ = clean(smoke_smiles(), Oracle())
    sizes = {"P_gen": 55, "P_judge_train": 25, "P_val": 13, "P_cal": 13, "P_test": 13}
    pools = split(rows, sizes, 42)
    assert pools == split(list(reversed(rows)), sizes, 42) or {
        key: {row.smiles for row in pool} for key, pool in pools.items()
    } == {
        key: {row.smiles for row in pool}
        for key, pool in split(list(reversed(rows)), sizes, 42).items()
    }
    assert sum(map(len, pools.values())) == len(rows)
    for left, right in combinations(pools.values(), 2):
        assert {row.scaffold for row in left}.isdisjoint(row.scaffold for row in right)


def test_graph_edges():
    assert graph("CCO").x.shape == (3, NODE_DIM)
    assert graph("CCO").edge_index.shape == (2, 4)
    assert graph("C").edge_attr.shape == (0, EDGE_DIM)
    assert graph("invalid") is None


def test_preprocessing_cache_reuses_exact_rows_and_recovers(tmp_path, monkeypatch):
    from guardrail_mol.data import cache

    raw = ["CCO", "CCN", "C"]
    rows, cap, hit = cache.cached_clean(raw, "corpus-a", tmp_path)
    assert not hit

    def unexpected_clean(*args):
        raise AssertionError("Warm cache must skip RDKit preprocessing")

    with monkeypatch.context() as patch:
        patch.setattr(cache, "clean", unexpected_clean)
        assert cache.cached_clean(raw, "corpus-a", tmp_path) == (rows, cap, True)

    next(tmp_path.glob("*.jsonl.gz")).write_bytes(b"incomplete data")
    assert cache.cached_clean(raw, "corpus-a", tmp_path) == (rows, cap, False)
    assert not cache.cached_clean(["CCO"], "corpus-b", tmp_path)[2]
