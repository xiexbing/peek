# Copyright 2026 Bing Xie
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end (CPU): peek's real patched SchedulePlanner.calc_priority on a real
sglang Python UnifiedTreeCore, with the native mirror dual-walk and the
native cLPM sort ON and both verifiers ON. Over many scheduling ticks with
arrivals, admissions (which insert into the cache, splitting nodes), evictions
and a reset, the native results must never disagree with the Python reference.

Runs in a subprocess: patch_hook reads its flags at import time.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("sglang")

SCRIPT = textwrap.dedent(r'''
    import os, random, sys
    # Flags are applied HERE, not in the parent env: a startup shim that imports
    # patch_hook (e.g. scripts/peek_sitecustomize on PYTHONPATH) would otherwise
    # install a second copy of the hooks underneath this test's.
    os.environ.update(dict(
        PEEK_ONLINE_CLPM="1", PEEK_ONLINE_CLPM_GROUP_MAJOR="1",
        PEEK_ONLINE_CLPM_DYNAMIC_LANE="1", PEEK_ONLINE_EVICTION="1",
        PEEK_ONLINE_EVICTION_MODE="cluster",
        PEEK_ONLINE_DUALWALK_VERIFY="1", PEEK_ONLINE_CLPM_VERIFY="1",
        SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python",
        PEEK_ONLINE_PHASE_DUMP_PATH=os.path.join(sys.argv[3], "phases_{pid}.json"),
    ))
    for k in [k for k in sys.modules if k.startswith("peek.online.engines.sglang")]:
        del sys.modules[k]
    from array import array
    from types import SimpleNamespace

    from sglang.srt.managers.scheduler import Scheduler
    # The real originals need a full engine; peek's wrappers call these first.
    Scheduler.process_input_requests = lambda self, recv_reqs: None
    Scheduler.get_next_batch_to_run = lambda self, *a, **k: None

    import sglang.srt.runtime_context as rc
    rc.get_parallel = lambda: SimpleNamespace(tp_size=1, pp_size=1)

    import peek.online.engines.sglang.patch_hook as ph
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
    from sglang.srt.managers.schedule_policies.rankers.lpm import LpmRanker
    from sglang.srt.sampling.sampling_params import SamplingParams
    import peek.online.lpm_integration as L
    sys.path.insert(0, sys.argv[1])
    import test_cache_mirror as T

    core = T._core()
    assert getattr(core, "_peek_mirror", None) is not None, "mirror not attached at init"

    class Cache:
        tree_core = core
        @property
        def root_node(self):
            return core.root_node

    planner = SchedulePlanner.__new__(SchedulePlanner)
    planner.ranker = LpmRanker()
    planner._lpm_with_priority = False
    planner._bounded = None
    planner.tree_cache = Cache()
    planner._touch_waiting_prefixes = lambda *a: None    # needs a server config
    sched = SimpleNamespace(waiting_queue=[], running_batch=None)

    def make_req(rid, toks):
        r = Req(rid, "", array("q", toks), SamplingParams())
        r.time_stats.set_wait_queue_entry_time()
        return r

    rng = random.Random(int(sys.argv[2]))
    V = 50
    groups = [[rng.randrange(V) for _ in range(rng.randrange(20, 120))] for _ in range(8)]
    nid = 0
    for tick in range(400):
        for _ in range(rng.randrange(0, 4)):          # arrivals
            g = groups[min(int(rng.paretovariate(1.0)) - 1, 7)]
            toks = g[: rng.randrange(len(g) // 2, len(g) + 1)] + [rng.randrange(V) for _ in range(rng.randrange(0, 30))]
            sched.waiting_queue.append(make_req(f"q{nid}", toks)); nid += 1
        Scheduler.process_input_requests(sched, [])    # peek _sync
        Scheduler.get_next_batch_to_run(sched)         # peek _sync (pre-pick)
        if not sched.waiting_queue:
            continue
        before = {r.rid for r in sched.waiting_queue}
        sched.waiting_queue = planner.calc_priority(sched.waiting_queue)
        assert {r.rid for r in sched.waiting_queue} == before
        assert planner._peek_ranked
        k = rng.randrange(0, 3)                        # admit head of the order
        for r in sched.waiting_queue[:k]:
            T._insert(core, list(r.origin_input_ids))
        del sched.waiting_queue[:k]
        if rng.random() < 0.3:                         # evict some leaves
            lv = T._leaves(core)
            for n in rng.sample(lv, min(len(lv), rng.randrange(1, 3))):
                core._remove_leaf_from_parent(n)
        if tick == 250:
            core.reset()

    p = ph._prof
    print("RESULT", p["mirror_walks"], p["mirror_reused"], p["mirror_fallbacks"],
          p["mirror_mismatches"], p["clpm_verify_ticks"], p["clpm_mismatches"],
          L._clpm_native_stats["native"], L._clpm_native_stats["stale_fallback"])
''')


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_native_scheduler_matches_reference_end_to_end(seed, tmp_path):
    here = os.path.dirname(os.path.abspath(__file__))
    script = tmp_path / "e2e.py"
    script.write_text(SCRIPT)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PEEK_ONLINE_")}
    out = subprocess.run([sys.executable, str(script), here, str(seed), str(tmp_path)], env=env,
                         capture_output=True, text=True, timeout=600)
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")]
    assert line, out.stdout[-2000:] + out.stderr[-4000:]
    walks, reused, fallbacks, mm, vticks, cmm, native, stale = map(int, line[0].split()[1:])
    assert fallbacks == 0 and mm == 0, line
    assert vticks > 100 and cmm == 0, line
    assert walks > 50 and native > 100, line
