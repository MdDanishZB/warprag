"""Live demo on the GPU (Kaggle T4): the Adaptive Search Explorer explains the real decision.

Needs the RAG corpus (rag.build_corpus + rag.embed), the SQuAD questions (rag.queries) and the trained
model (results/rag/adaptive_model.json); skipped otherwise.
"""
import numpy as np
import pytest

from conftest import requires_cupy

pytestmark = requires_cupy

K, NQ = 10, 512


def _have_corpus() -> bool:
    try:
        from bench import paths
        from rag.embed import embeddings_path
        from rag.queries import queries_paths
        return (embeddings_path().is_file() and queries_paths()["emb"].is_file()
                and (paths.results_dir("rag") / "adaptive_model.json").is_file())
    except Exception:
        return False


needs_corpus = pytest.mark.skipif(not _have_corpus(), reason="needs the RAG corpus, SQuAD questions and model")


@pytest.fixture(scope="module")
def corpus():
    from rag.embed import embeddings_path
    from rag.pipeline import ENGINE_FACTORIES
    from rag.queries import queries_paths
    emb = np.load(embeddings_path())
    p = queries_paths()
    q, gt = np.load(p["emb"])[:NQ], np.load(p["gt"])[:NQ, :K]      # first rows = SQuAD validation (test)
    eng = ENGINE_FACTORIES["warprag-ivf-adaptive"]()
    eng.build(emb)
    return emb, q, gt, eng


@needs_corpus
@pytest.mark.parametrize("lam_scale", [0.2, 1.0, 5.0])
def test_explanation_reproduces_the_kernel_decision(corpus, lam_scale):
    """The explorer's path (context -> pair features -> tree kernel -> cost rule) gives the same budget as
    the fused policy kernel in the real search, and the same vectors as AdaptiveIVF.work()."""
    import cupy as cp
    from app import explain as X
    from engine import ops
    _, q, _, base = corpus
    pol = base.policy.with_lam(base.policy.lam * lam_scale)
    eng = base.with_policy(pol)
    Q = cp.asarray(q)
    ctx = eng.context(Q, pol.k)
    Xp = ctx.pair_X()
    pred = cp.asnumpy(cp.clip(ops.tree_predict(Xp.reshape(-1, Xp.shape[2]), pol.trees), 0, 10)).reshape(len(q), -1)
    sizes = cp.asnumpy(ctx.sizes_r)
    m_explain = np.array([X.model_budget(pred[i], sizes[i], pol.lam, eng.p1, eng.P) for i in range(len(q))])
    eng.search(Q, K)
    m_kernel = cp.asnumpy(eng.last_m)
    same = m_explain == m_kernel
    assert same.mean() > 0.99, f"{(~same).sum()} of {len(q)} budgets differ"   # rare float ties only
    w = eng.work(Q, K)
    assert (w["lists"] == m_kernel).all()
    v = np.array([X.vectors(sizes[i], m_kernel[i]) for i in range(len(q))])
    assert (v == w["vectors"]).all()


@needs_corpus
def test_oracle_matches_a_direct_recomputation(corpus):
    """m* from the explorer equals the furthest rank (+1) of a true neighbour's list, recomputed in NumPy."""
    import cupy as cp
    from app import explain as X
    _, q, gt, eng = corpus
    probes = eng.base.probe(cp.asarray(q), eng.P)
    probes = cp.asnumpy(probes)
    lov = cp.asnumpy(eng.list_of_vector())
    for i in range(0, len(q), 7):
        m, beyond = X.oracle(X.ranks(gt[i], lov, probes[i]), eng.P)
        pos = {int(g): r for r, g in enumerate(probes[i])}
        rk = [pos.get(int(lov[j]), eng.P) for j in gt[i]]
        assert beyond == (max(rk) >= eng.P)
        assert m == (eng.P if beyond else max(rk) + 1)


@pytest.fixture(scope="module")
def lab():
    from app.live import LiveLab
    return LiveLab(use_llm=False)


@needs_corpus
def test_live_explain_end_to_end(lab):
    """LiveLab.explain on a real question: consistent numbers, kernel decision reproduced."""
    d = lab.adaptive_defaults()
    for lam in (d["lams"][0], d["lam95"], d["lams"][-1]):
        x = lab.explain("What causes the seasons on Earth?", lam)
        assert x["p1"] <= x["m_kernel"] <= x["P"]
        assert x["vectors_adaptive"] == sum(x["sizes"][:x["m_kernel"]])
        assert x["vectors_plain"] == sum(x["sizes"][:x["plain_nprobe"]])
        assert 0 <= x["recall_adaptive"] <= 1 and x["lat_adaptive_ms"] > 0
        assert len(x["passages"]["exact"]) == 5
    cheap = lab.explain("What causes the seasons on Earth?", d["lams"][0])
    rich = lab.explain("What causes the seasons on Earth?", d["lams"][-1])
    assert rich["m_kernel"] >= cheap["m_kernel"]


@needs_corpus
@pytest.mark.parametrize("engine", ["warprag-fused", "warprag-ivf", "warprag-ivf-adaptive"])
def test_ask_inspection(lab, engine):
    """Ask tab: exact marks agree with the exact engine; IVF passages come from groups the question searched."""
    r = lab.ask("What causes the seasons on Earth?", engine, 5, generate=False)
    ins = r["inspect"]
    assert "error" not in ins, ins
    assert ins["found"] == sum(p["exact"] for p in ins["passages"]) and ins["k"] == 5
    if engine == "warprag-fused":
        assert ins["found"] == 5 and ins["groups_scanned"] is None
    else:
        assert 1 <= ins["groups_scanned"] <= ins["groups_total"]
        assert all(p["where"].startswith("group #") for p in ins["passages"])  # never outside the searched groups
    if engine == "warprag-ivf-adaptive":
        assert ins["groups_scanned"] == int(lab.rag.engine(engine).last_m[0])


@needs_corpus
def test_uploaded_document_answers_from_its_own_page(lab, tmp_path):
    """Your documents: a small uploaded text is indexed on the GPU and a question finds the right page."""
    f = tmp_path / "planets.txt"
    f.write_text("The Sun is the star at the centre of the solar system. " * 25 + "\f"
                 + "Jupiter is the largest planet and has dozens of moons. " * 25)
    uid, info = lab.kb_upload(str(f))
    assert info["passages"] >= 2 and info["doc_list"][0]["title"] == "planets"
    r = lab.kb_ask(uid, "Which is the largest planet?", 3, generate=False)
    assert r["passages"][0]["title"] == "planets, p. 2"
    assert r["search_ms"] < 5 and r["n_passages"] == info["passages"]


@needs_corpus
def test_router_sweep_and_crowd(lab):
    """Router sweep on two batch sizes: equal-or-better recall for normal IVF; the crowd runs both engines
    on a real batch and the presenter's question rides along."""
    from app.router import Router
    from baselines.common import to_device
    from bench.router_sweep import sweep, test_questions
    q, gt = test_questions(1024)
    df = sweep(lab.rag.engine("warprag-ivf-adaptive"), to_device(q), gt, batches=(1, 1024), quick=True)
    assert set(df["engine"]) == {"plain", "adaptive"} and len(df) == 4
    r = Router(df, min_recall=0.0)
    assert r.recall["plain"] >= r.recall["adaptive"] - 1e-9
    assert r.choose(1)["engine"] == "plain"                       # the model's ~1 ms dominates one question
    lab._router = r
    x = lab.crowd(256, "auto", question="What causes the seasons on Earth?")
    assert x["n"] == 256 and x["own_question"] and len(x["passages"]) == 5
    assert all(v["qps"] > 0 and 0 < v["recall10"] <= 1 for v in x["results"].values())
    lab._router = None                                            # back to the saved sweep for other tests


@needs_corpus
@pytest.mark.parametrize("engine", ["warprag-fused", "warprag-ivf-adaptive"])
def test_ask_stream_stages_match_ask(lab, engine):
    """The streamed Ask tab yields embed -> search -> done with the same passages as ask()."""
    q = "What causes the seasons on Earth?"
    evs = list(lab.ask_stream(q, engine, 5, generate=False))
    assert [e["stage"] for e in evs] == ["embed", "search", "done"]
    ref = lab.ask(q, engine, 5, generate=False)
    assert [p["id"] for p in evs[1]["passages"]] == [p["id"] for p in ref["passages"]]
    assert evs[1]["search_ms"] > 0 and "error" not in evs[1]["inspect"]


@needs_corpus
def test_semantic_map_on_the_real_index(lab):
    """The map is built from this session's index and a real question lands on it."""
    lay = lab.map_layout()
    n_groups = lab.rag.engine("warprag-ivf-adaptive").base.nlist
    assert lay["cxy"].shape == (n_groups, 2) and lay["pxy"].shape[0] == lab.n
    x = lab.explain("What causes the seasons on Earth?")
    q = x["map"]
    assert q is not None and all(0 <= v <= 1000 for v in q["star"]) and q["m"] == x["m_kernel"]
    assert len(q["found"]) == len(x["passages"]["adaptive"])
