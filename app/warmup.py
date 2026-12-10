"""Warm-up and system check for the live demo: run before the audience arrives, not on the first click.

    python -m app.warmup              # check only (live lab, prints the checklist)
The dashboard runs warm_up() at start-up in live mode (skip with --no-warmup) and shows the result in its
"System check" panel.

Each step builds or compiles what a tab would otherwise build on its first click (indexes, NVRTC kernels, the
LLM, the race engines, the timeline indexes), and reports ok / warn / fail with a short detail. A failing step
never stops the others: the checklist says what to fix (or to start with --offline) before going on stage.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "ok", "warn", "fail"
MARK = {OK: "✓", WARN: "⚠", FAIL: "✗"}


@dataclass
class Check:
    name: str
    status: str
    detail: str
    seconds: float = 0.0


def _run(name: str, fn) -> Check:
    """fn() -> (status, detail); exceptions become a failed check with the error message."""
    t0 = time.perf_counter()
    try:
        status, detail = fn()
    except Exception as e:  # noqa: BLE001 - a check reports, it never raises
        status, detail = FAIL, f"{type(e).__name__}: {str(e)[:160]}"
    return Check(name, status, detail, time.perf_counter() - t0)


def gpu_check() -> tuple[str, str]:
    import cupy as cp

    free, total = cp.cuda.runtime.memGetInfo()
    name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    st = OK if free > 1.0e9 else WARN
    return st, f"{name}: {free / 2**30:.1f} of {total / 2**30:.1f} GB free"


def snapshot_check(saved=None) -> tuple[str, str]:
    """Is there an offline backup (results/demo) to fall back to?"""
    from app.results import Saved

    s = saved or Saved()
    q = s.snapshot("questions.json")
    files = [f for f in ("chat_cache.json", "explain_cache.json", "race.json") if s.snapshot(f)]
    if not q:
        return WARN, "no snapshot in results/demo: record one with python -m app.snapshot (offline backup)"
    return OK, f"recorded {q.get('created', '?')} on {q.get('gpu', '?')}: {', '.join(files) or 'no caches'}"


def warm_up(lab, quick: bool = False) -> list[Check]:
    """Build and compile everything the live tabs use; returns the checklist (also stored as lab.health)."""
    from app.snapshot import CANDIDATES

    q = CANDIDATES[0]
    checks = [_run("GPU", gpu_check)]

    def engines():
        bad = getattr(lab.rag, "engine_errors", {})
        for e in lab.engines():
            lab.ask(q, e, 5, generate=False)  # first search compiles that engine's kernels
        detail = f"{len(lab.engines())} ready: {', '.join(lab.engines())}"
        return (WARN, detail + f"; unavailable: {', '.join(bad)}") if bad else (OK, detail)
    checks.append(_run("Search engines (kernels compiled)", engines))

    def llm():
        if lab.rag.generator is None:
            return WARN, "answer generation off (--no-llm)"
        r = lab.ask(q, "warprag-fused", 5, generate=True)
        name = getattr(lab, "llm_label", "language model")
        err = getattr(lab.rag.generator, "last_error", None)
        if err:
            return FAIL, f"{name}: {err}"
        return OK, f"{name}: answered in {r['generate_ms'] / 1e3:.1f} s"
    checks.append(_run("Language model", llm))

    def explorer():
        x = lab.explain(q)
        return (OK if x["decision_matches"] else WARN,
                f"budget {x['m_kernel']} groups, oracle {x['m_oracle']}; explanation "
                + ("matches the kernel" if x["decision_matches"] else "differs from the kernel (float tie)"))
    checks.append(_run("Adaptive search explorer", explorer))

    def semantic_map():
        lay = lab.map_layout()
        return OK, f"{len(lay['cxy'])} groups laid out, {len(lay['sample']):,} passages drawn"
    checks.append(_run("Semantic map", semantic_map))

    def router():
        r = lab.router()
        if r is None:
            return WARN, "no results/rag/router_sweep.csv: run python -m bench.router_sweep"
        lab.crowd(64, "auto")  # builds the plain-IVF engine at the router's nprobe, loads the test questions
        co = r.crossover()
        return OK, (f"crossover at {co:,} questions per batch" if co else "adaptive IVF never faster in the sweep")
    checks.append(_run("Router (Many users)", router))

    def library():
        info = lab.library_info()
        if info is None:
            return WARN, "no library (optional): python -m rag.library build"
        lab.kb_ask("library", q, 3, generate=False)
        return OK, f"{info['docs']} documents, {info['pages']:,} pages, {info['passages']:,} passages"
    checks.append(_run("Your documents library", library))

    if not quick:
        def race():
            from app.live import RACE_ORDER
            lab.ground_truth()
            for name in RACE_ORDER:
                lab._race_engine(name)
            return OK, f"{len(RACE_ORDER)} engines built, ground truth ready"
        checks.append(_run("Benchmark race engines", race))

        def timelines():
            for c in ("kmeans", "skewed"):
                lab._ivf(c)
            return OK, "balanced and skewed indexes built"
        checks.append(_run("Inside the GPU indexes", timelines))

    checks.append(_run("Offline backup", snapshot_check))
    lab.health = checks
    return checks


def summary(checks: list[Check]) -> str:
    worst = FAIL if any(c.status == FAIL for c in checks) else WARN if any(c.status == WARN for c in checks) else OK
    return {OK: "all checks passed", WARN: "ready, with warnings", FAIL: "something failed: see below"}[worst]


def print_checks(checks: list[Check]) -> None:
    print(f"System check: {summary(checks)}")
    for c in checks:
        print(f"  {MARK[c.status]} {c.name:<36} {c.detail}  ({c.seconds:.1f} s)")


def main() -> None:
    from app.live import LiveLab

    print_checks(warm_up(LiveLab(use_llm="--no-llm" not in sys.argv), quick="--quick" in sys.argv))


if __name__ == "__main__":
    main()
