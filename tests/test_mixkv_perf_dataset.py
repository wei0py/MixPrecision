"""Schema and generator checks for MixKV engine-performance datasets."""

import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PERF = ROOT / "dataset" / "mixkv-perf"


class MixKVPerfDatasetTest(unittest.TestCase):
    def test_decode_trace_phases(self):
        phase_times = runpy.run_path(str(PERF / "check_decode_trace.py"))["phase_times"]
        steps = [(0, 1, "CausalConv1d"), (10, 1, "_categorical_sample_kernel"),
                 (13, 2, "_scatter_num_accepted_kernel"), (18, 1, "aclnnArange_A"),
                 (22, 1, "aclnnEmbedding_B")]
        times = phase_times(steps, 26)
        self.assertEqual(times["sample_and_post"], 5)
        self.assertEqual(times["post_to_prepare"], 3)
        self.assertEqual(sum(times.values()), 26)
        for broken in (steps[:-1], steps + steps[-1:], steps[:3] + [(23, 1, "aclnnArange_A"), steps[-1]]):
            with self.assertRaises(ValueError):
                phase_times(broken, 26)

    def test_decode_trace_window(self):
        summarize = runpy.run_path(str(PERF / "check_decode_trace.py"))["summarize"]
        for mixed in (False, True):
            events = []
            for step in range(6):
                tasks = ["CausalConv1d"] * 24 + ["MatMulV2"]
                tasks.extend(["FusedInferAttentionScore"] * (16 if mixed else 8))
                if step < 5:
                    tasks.append("_categorical_sample_kernel")
                events.extend({"Name": name, "Start Time(us)": str(step * 100 + j),
                               "Duration(us)": "1"} for j, name in enumerate(tasks))
            result = summarize(events, mixed)
            self.assertEqual(result["attention"], [16 if mixed else 8] * 4)
            self.assertEqual(result["interval"], [100] * 4)
            self.assertEqual(result["attention_bf16"], [8] * 4)
            self.assertEqual(result["attention_int8"], [8 if mixed else 0] * 4)
            if mixed:
                result = summarize(events, True, batch=32, width=16, int8=12)
                self.assertEqual(result["attention"], [16] * 4)
                with self.assertRaises(ValueError):
                    summarize(events, True, batch=32, width=16, int8=7)
            else:
                result = summarize(events, True, batch=24, width=9, int8=9)
                self.assertEqual(result["attention_int8"], [8] * 4)
                self.assertEqual(result["attention_bf16"], [0] * 4)
            with self.assertRaises(ValueError):
                summarize(events, not mixed)
            with self.assertRaises(ValueError):
                summarize(events[1:], mixed)

    def test_balanced_order_preserves_assignment_and_outputs(self):
        mod = runpy.run_path(str(PERF / "capacity_order.py"))
        with self.assertRaises(ValueError):
            mod["balanced_order"](6)
        with self.assertRaises(ValueError):
            mod["balanced_order"](24, 7)
        self.assertEqual(mod["rotate_prompts"]([1, 2, 3, 4], 2), [3, 4, 1, 2])
        with self.assertRaises(ValueError):
            mod["rotate_prompts"]([1, 2], 2)
        self.assertEqual(mod["balanced_order"](24, 4),
                         [*range(4), *range(6, 18), 4, 5, *range(18, 24)])
        for count in (8, 16, 24, 32):
            for width in range(1, count // 4 + 1):
                order = mod["balanced_order"](count, width)
                self.assertEqual(sorted(order), list(range(count)))
        self.assertEqual(mod["balanced_order"](32, 4),
                         [*range(4), *range(8, 20), *range(4, 8), *range(20, 32)])
        for n in (8, 16, 24, 32):
            prompts = list(range(n))
            params = ["bf16"] * (n // 4) + ["int8"] * (n * 3 // 4)

            def generate(rows, modes, use_tqdm):
                self.assertEqual(modes, ["bf16", "int8", "int8", "int8"] * (n // 4))
                self.assertEqual(modes, [params[i] for i in rows])
                return rows

            engine = SimpleNamespace(generate=generate)
            self.assertEqual(mod["generate_ordered"](engine, prompts, params, True), prompts)

    def test_teacher_reorders_and_skips_prefill(self):
        import numpy as np

        class Tokens(np.ndarray):
            device = "cpu"
            def copy_(self, values):
                self[:] = values

        def sample(*args):
            return (SimpleNamespace(sampled_token_ids=np.array([[2], [3]]).view(Tokens)),)

        prompts = [[1] * 64, [2] * 64]
        runner = SimpleNamespace(sample=sample, req_states=SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=np.asarray(prompts))))
        batch = SimpleNamespace(req_ids=["b", "a"], idx_mapping_np=[1, 0],
                                query_start_loc_np=[0, 32, 64], num_computed_tokens_np=[0, 0])
        mock = SimpleNamespace(precision=None, prompts_for=None)
        torch = SimpleNamespace(tensor=lambda x, **kwargs: np.asarray(x))
        with patch.object(sys, "path", [str(PERF), *sys.path]), patch.dict(sys.modules, {"run_budget": mock, "torch": torch}):
            install = runpy.run_path(str(PERF / "capacity_teacher.py"))["install"]
            finish = install(runner, prompts, [[3], [4]])
            self.assertEqual(runner.sample(None, batch, None)[0].sampled_token_ids.tolist(), [[2], [3]])
            batch.num_computed_tokens_np = [32, 32]
            self.assertEqual(runner.sample(None, batch, None)[0].sampled_token_ids.tolist(), [[4], [3]])
            self.assertEqual(finish(), [0, 1])
            self.assertIs(runner.sample, sample)

            def fingerprint(cut):
                finish = install(runner, prompts, [[3], [4]], check_schedule=True)
                for start, size in ((0,cut),(cut,64-cut)):
                    batch.num_computed_tokens_np = [start, start]
                    batch.query_start_loc_np = [0, size, size * 2]
                    runner.sample(None, batch, None)
                diff, schedule = finish()
                self.assertEqual(diff, [0, 1])
                return schedule

            self.assertEqual(fingerprint(32), fingerprint(32))
            self.assertNotEqual(fingerprint(32), fingerprint(31))

    def test_capacity_steady_pairs(self):
        summarize = runpy.run_path(str(PERF / "check_capacity.py"))["summarize"]
        rows = []
        for run in range(-1, 4):
            for path in (["fused", "bf16"] if run % 2 else ["bf16", "fused"]):
                rows.append({
                    "batch": 8, "length": 16384, "mib": 13312, "address_rows": 1001,
                    "run": run, "path": path, "ids": [[7] * (4 if run < 0 else 96)] * 8,
                    "seconds": 100 if run <= 0 else run * (2 if path == "bf16" else 1),
                    "queue_ms": 1, "preemptions": 0, "active": 8, "decode": 8,
                    "pages": 208, "units": 416 if path == "bf16" else 260, "late": 0,
                    "replay": 80, "tail_replay": 0, "eager": 16, "extra_calls": 0,
                })
        result = summarize(rows)
        self.assertEqual(result["relative"], 2)
        self.assertEqual(result["capacity"], 1000)
        wide = [r | {"nd_tile": 512, "logical_block": 1024, "actual_tile": 512,
                     "compact_static_nd": True, "unpad_gdn": True} for r in rows]
        self.assertEqual(summarize(wide)["nd_tile"], 512)
        prefill = [r | {"prefill_span": True, "prefill_tile": True, "span_rows": 8192,
                        "tiled_rows": 4096 if r["path"] == "fused" else 0} for r in wide]
        self.assertEqual(summarize(prefill)["fused"]["tiled_rows"], [4096] * 3)
        fresh = [r | {"fresh_kv": True, "fresh_rows": r["tiled_rows"]} for r in prefill]
        self.assertEqual(summarize(fresh)["fused"]["fresh_rows"], [4096] * 3)
        half = [r | {"bf16_requests": 4} for r in fresh]
        self.assertEqual(summarize(half)["bf16_requests"], 4)
        paired = [r | {"capture_map": True, "direct_fia": True, "paired_kv": True,
                       "paired_replay": 80 if r["path"] == "fused" else 0} for r in half]
        self.assertEqual(summarize(paired)["fused"]["paired_replay"], [80] * 3)
        for path, n in (("fused", 0), ("fused", 81), ("bf16", 1)):
            with self.assertRaisesRegex(ValueError, "paired KV"):
                summarize([r | {"paired_replay": n} if r["path"] == path else r for r in paired])
        for change in ({"bf16_requests": 8}, {"bf16_requests": 0}, {"balance_order": 2},
                       {"interleave": True}, {"bf16_requests": True}):
            with self.assertRaisesRegex(ValueError, "BF16 group"):
                summarize([r | change for r in half])
        with self.assertRaisesRegex(ValueError, "INT8 assignment"):
            summarize([r | {"fresh_rows": 65537} if r["path"] == "fused" else r for r in half])
        for change in ({"fresh_rows": 4095}, {"fresh_rows": 0}, {"prefill_tile": False}):
            with self.assertRaises(ValueError):
                summarize([r | change if r["path"] == "fused" else r for r in fresh])
        for key, value in (("span_rows", 0), ("span_rows", 9999999), ("tiled_rows", 0)):
            with self.assertRaisesRegex(ValueError, "coverage"):
                summarize([r | {key: value} if r["path"] == "fused" else r for r in prefill])
        with self.assertRaises(ValueError):
            summarize([r | {"async_nd": True} for r in wide])
        asynchronous = [r | {"async_nd": True, "reserve_generation": True} for r in wide]
        self.assertTrue(summarize(asynchronous)["async_nd"])
        with self.assertRaisesRegex(ValueError, "aligned prefill"):
            summarize([r | {"align_prefill": True} for r in asynchronous])
        aligned = [r | {"align_prefill": True, "chunk": 8224} for r in asynchronous]
        self.assertEqual(summarize(aligned)["chunk"], 8224)
        with self.assertRaises(ValueError):
            summarize(asynchronous[:-1] + [asynchronous[-1] | {"direct_fia": True}])
        with self.assertRaises(ValueError):
            summarize(asynchronous[:-1] + [asynchronous[-1] | {"async_nd": False}])
        for change in ({"actual_tile": 128}, {"logical_block": 640}, {"compact_static_nd": False}):
            with self.assertRaisesRegex(ValueError, "geometry"):
                summarize([r | change for r in wide])
        state_rows = [r | {"state_ids": True, "physical_units": 1000, "address_rows": 1097,
                           "reserve_generation": True} for r in wide]
        self.assertEqual(summarize(state_rows)["capacity"], 1000)
        with self.assertRaisesRegex(ValueError, "logical and physical"):
            summarize([r | {"physical_units": 1096} for r in state_rows])
        long_rows = [row | {"tokens": 1024, "ids": [[7] * (4 if row["run"] < 0 else 1024)] * 8}
                     for row in rows]
        self.assertEqual(summarize(long_rows)["fused"]["tps"], 4096)
        with self.assertRaises(ValueError):
            summarize([r | {"tokens": 512} for r in long_rows])
        compare = runpy.run_path(str(PERF / "check_capacity.py"))["compare"]
        candidate = [row | {"resident": 12, "resident_graphs": 4, "peak_reserved": 1024,
                            "prefill_ms": 23, "decode_ms": 42} for row in rows]
        candidate[-1]["ids"] = [[8] * 96] + rows[-1]["ids"][1:]
        self.assertEqual(compare(candidate, rows)["bf16"]["exact_vs_reference"], [8, 8, 7])
        with self.assertRaises(ValueError):
            compare([r | {"chunk": 2048} for r in candidate], rows)
        with self.assertRaisesRegex(ValueError, "prompt_shift"):
            compare([r | {"prompt_shift": 4} for r in candidate], rows)
        with self.assertRaises(ValueError):
            summarize(candidate[:-1] + [candidate[-1] | {"resident_graphs": 13}])
        with self.assertRaises(ValueError):
            summarize(candidate[:-1] + [candidate[-1] | {"interleave": True}])
        settled = [row | {"settle": True, "capture": 0, "tail_capture": 0,
                          "interleave": False, "chunk": 8192} for row in candidate]
        capped = [r | {"active_limit": 8} for r in settled]
        self.assertEqual(summarize(capped)["active_limit"], 8)
        with self.assertRaisesRegex(ValueError, "occupancy"):
            summarize([r | {"active_limit": 7} for r in settled])
        extra = [row | {"run": -2 - i // 2} for i, row in enumerate(settled[2:6])]
        read_log = runpy.run_path(str(PERF / "check_capacity.py"))["read_log"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capacity.log"
            ordered = settled[:2] + extra + settled[2:]
            path.write_text("".join(("SETTLE " if r["run"] < -1 else "CAPACITY ")
                                    + json.dumps(r) + "\n" for r in ordered))
            self.assertTrue(summarize(read_log(path))["settle"])
            path.write_text(path.read_text().replace("SETTLE ", "SKIP ", 1))
            with self.assertRaises(ValueError):
                read_log(path)
        with self.assertRaises(ValueError):
            summarize(settled[:-1] + [settled[-1] | {"tail_capture": 1}])
        self.assertEqual(result["exact"], [8, 8, 8])
        self.assertIs(result["state_ids"], False)
        self.assertNotIn("ids", json.dumps({k: v for k, v in result.items() if k != "state_ids"}))
        with self.assertRaises(ValueError):
            summarize([row | {"eager_only": True} for row in rows])
        eager = summarize([row | {"eager_only": True, "replay": 0} for row in rows])
        self.assertTrue(eager["eager_only"])
        for change in ({"address_rows": 800}, {"units": 1001}, {"ids": []}, {"path": "fused"}):
            with self.assertRaises(ValueError):
                summarize(rows[:-1] + [rows[-1] | change])
        with self.assertRaises(ValueError):
            summarize(rows[2:])

    def test_paired_quality_detects_regression_without_net_loss(self):
        check = runpy.run_path(str(PERF / "check_capacity_quality.py"))["summarize"]
        tasks = [{"id": str(i), "benchmark": "needle", "precision": "bf16" if i % 8 < 2 else "int8",
                  "bf16": i != 3, "fused": i != 4, "exact": i not in (3, 4)} for i in range(24)]
        data = {"tasks": tasks, "kind": "retrieval", "length": 16384, "replay": {}}
        result = check(data)["summary"]["needle"]
        shifted = [r | {"precision": "bf16" if 2 <= i % 8 < 6 else "int8"}
                   for i, r in enumerate(tasks)]
        custom = data | {"tasks": shifted, "prompt_shift": 2, "bf16_requests": 4, "compact_static_nd": True}
        self.assertEqual(check(custom)["summary"]["needle"]["int8"], 12)
        for change in ({"prompt_shift": 0}, {"prompt_shift": 8}, {"bf16_requests": 2}):
            with self.assertRaises(ValueError):
                check(custom | change)
        self.assertEqual((result["bf16"], result["fused"]), (23, 23))
        self.assertEqual((result["lost"], result["gained"]), (1, 1))
        with self.assertRaises(ValueError):
            check(data | {"tasks": tasks[:-1] + [tasks[0]]})
        with self.assertRaises(ValueError):
            check(data | {"tasks": tasks[:-1]})

    def test_holdout_quality(self):
        cases = runpy.run_path(str(PERF / "holdout_quality.py"))["cases"]
        score = runpy.run_path(str(ROOT / "dataset/harness/score.py"))["score_item"]
        rows = list(cases())
        self.assertEqual(rows, list(cases()))
        self.assertNotEqual(rows, list(cases(910)))
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            route = runpy.run_path(str(PERF / "capacity_quality.py"))["quality_modes"]
        inputs = [(row, None) for row in rows]
        self.assertEqual(route(inputs, 32, True), ["int8"] * 12 + ["bf16"] * 16)
        self.assertEqual(route(inputs, 32, True, True), ["int8"] * 6 + ["bf16"] * 22)
        self.assertEqual(route([({"requires_event_order": True}, None)], 8, True, True), ["bf16"])
        self.assertEqual(len({r["id"] for r in rows}), 28)
        self.assertEqual(sum(bool(r.get("tools")) for r in rows), 16)
        for r in rows:
            if r["score"] == "exact":
                answer = r["expected"]
                self.assertIn(answer, r["prompt"])
            else:
                self.assertIn(json.dumps(r["tools"], sort_keys=True), r["prompt"])
                calls = r["expected_calls"]
                answer = json.dumps(calls[0]) if calls else "NO_CALL"
                if calls:
                    schema = next(t for t in r["tools"] if t["name"] == calls[0]["name"])
                    self.assertEqual(set(schema["parameters"]["required"]), set(calls[0]["arguments"]))
            self.assertTrue(score(r, answer)["ok"])
            self.assertFalse(score(r, "wrong")["ok"])

    def test_steady_task_timing(self):
        check = runpy.run_path(str(PERF / "check_capacity_quality.py"))["task_summary"]
        tasks = [{"benchmark": name, "bf16": True, "fused": True, "exact": True,
                  "precision": "int8" if n == 6 else "bf16"}
                 for name,n in (("ruler-niah",6),("longbench-offline",6),
                                ("bfcl-offline",8),("tau2-retail-offline",8)) for _ in range(n)]
        stable = {path: [dict(seconds=v*scale, capture=0, preemptions=0, replay=5)
                         for v in (1,3,2)] for path,scale in (("bf16",2),("fused",1))}
        record = dict(protect_tools=True, long_quality=True, length=16384, batch=8,
                      prompt_range=[16384]*2, tokens=2048, mib=13312, steady=stable,
                      counts={"bf16": 280, "fused": 280}, tasks=tasks)
        self.assertEqual(check(record)["relative"], 2)
        self.assertNotIn("tasks", check(record))
        for field in ("capture", "preemptions", "replay"):
            stable["bf16"][0][field] += 1
            with self.assertRaises(ValueError):
                check(record)
            stable["bf16"][0][field] -= 1

    def test_tool_routing_and_scoring(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            route = runpy.run_path(str(PERF / "capacity_quality.py"))["quality_modes"]
        check = runpy.run_path(str(PERF / "check_capacity_quality.py"))["summarize"]
        inputs = [({}, None)] * 12 + [({"tools": ["tool"]}, None)] * 16
        self.assertEqual(route(inputs[:8], 8, False, bf16_requests=4), ["bf16"]*4 + ["int8"]*4)
        modes = route(inputs, 8, True)
        self.assertEqual(modes, ["int8"] * 12 + ["bf16"] * 16)
        self.assertEqual(route(inputs[:8], 8, False), ["bf16"] * 2 + ["int8"] * 6)
        tasks = [{"id": str(i), "benchmark": "bfcl-offline" if i >= 12 else "ruler-niah",
                  "precision": mode, "bf16": True, "fused": True, "exact": True}
                 for i, mode in enumerate(modes)]
        record = {"kind": "offline", "protect_tools": True, "length": 32768,
                  "tasks": tasks, "replay": {}, "calibration_peak": 110}
        self.assertEqual(check(record)["summary"]["bfcl-offline"]["int8"], 0)
        with self.assertRaisesRegex(ValueError, "calibration"):
            check(record | {"calibration_peak": 0})
        tasks[-1]["precision"] = "int8"
        with self.assertRaisesRegex(ValueError, "assignment"):
            check(record)

    def test_transfer_quality(self):
        with patch.object(sys, "path", [str(PERF), str(ROOT / "dataset/harness"), *sys.path]):
            cases = runpy.run_path(str(PERF / "transfer_quality.py"))["cases"]
            route = runpy.run_path(str(PERF / "capacity_quality.py"))["quality_modes"]
            score = runpy.run_path(str(ROOT / "dataset/harness/score.py"))["score_item"]
        check = runpy.run_path(str(PERF / "check_capacity_quality.py"))["summarize"]
        suite = cases()
        self.assertEqual(suite, cases())
        short = cases(289, short_events=True)
        self.assertEqual(sorted(len(r["prompt"].splitlines()[1].split(", "))
                                for r in short if r["benchmark"] == "gates"),
                         list(range(5, 11)))
        self.assertNotEqual({r["expected"] for r in suite if r["benchmark"] == "join"},
                            {r["expected"] for r in short if r["benchmark"] == "join"})
        single = cases(289, short_events=True, single_gate=True)
        ordered = route([(r, None) for r in single], 16, True, True, True)
        self.assertEqual(ordered.count("int8"), 15)
        for r, mode in zip(single, ordered):
            self.assertEqual(mode, "bf16" if r["benchmark"] in ("curation", "gates") else "int8")
        outcomes = []
        for item, original in zip(single, short, strict=True):
            if item["benchmark"] != "gates":
                self.assertEqual(item, original)
                continue
            self.assertEqual(item["prompt"].splitlines()[:2], original["prompt"].splitlines()[:2])
            target = item["prompt"].split("gate ")[1][0]
            last = [x for x in item["prompt"].splitlines()[1].split(", ") if x.endswith(target)][-1]
            self.assertEqual(item["expected"], "OPEN" if last.startswith("open") else "CLOSED")
            outcomes.append(item["expected"])
        self.assertEqual(sorted(outcomes), ["CLOSED"] * 3 + ["OPEN"] * 3)
        self.assertEqual(len({r["id"] for r in suite}), 28)
        for item in suite:
            if item["score"] == "exact":
                text = item["expected"]
            else:
                text = json.dumps(item["expected_calls"][0]) if item["expected_calls"] else "NO_CALL"
            self.assertTrue(score(item, text)["ok"])
        read = {"annotations": {"readOnlyHint": True}}
        for other in ({}, {"annotations": None}, {"annotations": {"readOnlyHint": 1}}, "unknown"):
            self.assertEqual(route([({"tools": [read, other]}, None)], 8, True, False, True), ["bf16"])
        for allow in (False, True):
            modes = route([({"tools": r.get("tools")}, None) for r in suite], 16, True, False, allow)
            self.assertEqual(modes.count("int8"), 21 if allow else 12)
            tasks = [dict(id=r["id"], benchmark=r["benchmark"], precision=m,
                          bf16=True, fused=True, exact=True) for r, m in zip(suite, modes)]
            record = dict(transfer_suite=True, long_quality=True, protect_tools=True,
                          allow_readonly_int8=allow, length=16384, prompt_range=[16384]*2,
                          kind="offline", tasks=tasks, replay={})
            self.assertEqual(check(record, steady=True)["summary"]["curation"]["int8"], 0)
            with self.assertRaises(ValueError):
                check(record | {"allow_readonly_int8": not allow}, steady=True)
            with self.assertRaises(ValueError):
                check(record | {"transfer_suite": False, "allow_readonly_int8": True}, steady=True)

    def test_long_quality_preserves_task(self):
        tokenizer = SimpleNamespace(
            apply_chat_template=lambda messages, **kw: messages[0]["content"] + "<answer>",
            encode=lambda text, **kw: list(text.encode()),
        )
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            extend = runpy.run_path(str(PERF / "capacity_quality.py"))["extended_ids"]
        for n in (16384, 32768):
            tokens = extend(tokenizer, "Original question", n, [65] * n)
            self.assertEqual(len(tokens), n)
            self.assertTrue(bytes(tokens).endswith(b"Original question<answer>"))
        with self.assertRaises(ValueError):
            extend(tokenizer, "Original question", 8, [65] * 50)
        with self.assertRaises(ValueError):
            extend(tokenizer, "Original question", 2048, [])
        check = runpy.run_path(str(PERF / "check_capacity_quality.py"))["summarize"]
        with self.assertRaisesRegex(ValueError, "exact-length"):
            check({"length": 16384, "tasks": [], "long_quality": True, "prompt_range": [42, 16384]})

    def test_capacity_needle(self):
        tokenizer = SimpleNamespace(
            apply_chat_template=lambda messages, **kw: messages[0]["content"],
            encode=lambda text, **kw: list(text.encode()),
        )
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            needle = runpy.run_path(str(PERF / "capacity_quality.py"))["needle"]
        for length in (16384, 32768):
            for i in range(8):
                case, ids = needle(tokenizer, length, i)
                self.assertEqual(len(ids), length)
                self.assertEqual(bytes(ids).count(case["expected"].encode()), 1)
                self.assertEqual(needle(tokenizer, length, i), (case, ids))

    def test_ray_budget_uses_matching_length_baseline(self):
        driver = runpy.run_path(str(PERF / "ray_budget.py"))
        self.assertEqual(len(set(driver["cases"]())), 8)
        runs = {(n, m): {"tps": n if m == "bf16" else n / 2, "ids": [[1], [m]]}
                for n, m in driver["cases"]()}
        rows = list(driver["summarize"](runs))
        self.assertEqual([r["relative_tps"] for r in rows], [1, .5, .5, .5] * 2)
        self.assertEqual([r["exact_vs_bf16"] for r in rows], [2, 1, 1, 1] * 2)
        self.assertTrue(all("ids" not in r for r in rows))

    def test_ray_native_pairing(self):
        driver = runpy.run_path(str(PERF / "ray_budget.py"))
        self.assertEqual(driver["setup"]("old_packed", "new", "old"), ("packed", "old"))
        self.assertEqual(driver["setup"]("nd", "new", "old"), ("fixed", "new"))
        for plan, count in [("split", 8), ("short", 5), ("repeat", 6)]:
            runs = {(n, m): {"tps": n * (2 if m == "old_fixed" else 1), "ids": [[n]]}
                    for n, m in driver["cases"](plan)}
            self.assertEqual(len(runs), count)
            for row in driver["summarize"](runs):
                self.assertEqual("relative_tps" in row, plan != "split")
                if row["variant"] in ("nd", "packed") and plan != "repeat":
                    self.assertEqual(row["relative_to_previous"], .5 if row["variant"] == "nd" else 1)
                    self.assertEqual(row["exact_vs_previous"], 1)

    def test_ray_load_and_fuse_plans(self):
        driver = runpy.run_path(str(PERF / "ray_budget.py"))
        settings = driver["workload"]
        self.assertEqual(settings("load", 64, 24576), (64, 24576, 32, 2))
        self.assertEqual(settings("fuse"), (16, 8192, 64, 3))
        self.assertEqual(settings("repeat", repeats=1), (16, 36864, 64, 1))
        self.assertEqual(driver["cases"]("load"), [(4096, m) for m in ("bf16", "nd", "packed")])
        self.assertEqual(driver["cases"]("fuse"), [(320, m) for m in ("bf16", "old_packed", "packed")])
        for args in [(3,), (0,), (16, -1), (16, 8192, 0)]:
            with self.assertRaises(ValueError):
                settings("load", *args)

    def test_steady_budget_drops_first_full_batch_and_pairs_rounds(self):
        driver = runpy.run_path(str(PERF / "ray_budget.py"))
        self.assertEqual(driver["workload"]("steady-short"), (16, 8192, 64, 8))
        self.assertEqual(driver["workload"]("steady-load", 64), (64, 8192, 32, 5))
        self.assertEqual(driver["workload"]("steady-long"), (16, 36864, 64, 5))
        with self.assertRaises(ValueError):
            driver["workload"]("steady-long", repeats=3)
        batches = {}
        for key in driver["cases"]("steady-short"):
            rates = [1, 20, 20, 30] if key[1] == "bf16" else [999, 22, 21, 27]
            batches[key] = [
                {"length": 320, "run": i, "batch": 4, "tokens": 64, "mib": 8192,
                 "ids": [[i]] * 4, "tps": rate,
                 "timing": {"queue_ms": 1, "prefill_ms": i, "decode_ms": 2, "preemptions": int(i == 0)}}
                for i, rate in enumerate(rates)]
        _, mixed = driver["steady_summary"](batches)
        self.assertEqual(mixed["tps"], [22, 21, 27])
        self.assertEqual(mixed["wins"], 2)
        self.assertEqual(mixed["median_prefill_ms"], 2)
        self.assertEqual(mixed["relative_tps"], 1.1)
        self.assertEqual(mixed["preemptions"], 0)
        self.assertEqual(mixed["exact_vs_bf16"], [4, 4, 4])
        self.assertNotIn("ids", mixed)
        for option in ("chunk", "graph_requested", "mlp_graph", "interleave"):
            batches[320, "packed"][2][option] = 1
            with self.assertRaises(ValueError):
                list(driver["steady_summary"](batches))
            del batches[320, "packed"][2][option]
        batches[320, "packed"][2]["mib"] = 16
        with self.assertRaises(ValueError):
            list(driver["steady_summary"](batches))

    def test_budget_worker_removes_hooks(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            worker = runpy.run_path(str(PERF / "run_budget.py"))["BudgetWorker"]()
        callbacks = []
        removed = []

        def register(fn, **kwargs):
            callbacks.append(fn)
            return SimpleNamespace(remove=lambda: removed.append(fn))

        layer = SimpleNamespace(register_forward_hook=register,
                               register_forward_pre_hook=register)
        layer.mlp = layer.self_attn = SimpleNamespace(register_forward_hook=register,
                                                       register_forward_pre_hook=register)
        core = SimpleNamespace(layers=[layer])
        model = SimpleNamespace(language_model=SimpleNamespace(model=core))
        worker.get_model = lambda: model
        self.assertEqual(worker.start_budget_probe(), 6)
        for fn in callbacks:
            fn(None, (), {"hidden_states": SimpleNamespace(shape=(16, 256))})
        stats = worker.stop_budget_probe()
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0]["rows"], 16)
        self.assertGreaterEqual(stats[0]["stack"], 0)
        self.assertEqual(callbacks, removed)
        self.assertFalse(hasattr(model, "_mix_probe"))

    def test_budget_event_profile_resolves_after_synchronization(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            probe = runpy.run_path(str(PERF / "run_budget.py"))
        calls = []
        def elapsed(end):
            self.assertEqual(calls, ["sync"])
            return end

        step = {"full": 0, "events": [("full", SimpleNamespace(elapsed_time=elapsed), 1.25)]}
        model = SimpleNamespace(_mix_probe=([step], []))
        npu = SimpleNamespace(synchronize=lambda: calls.append("sync"))
        with patch.dict(sys.modules, {"torch": SimpleNamespace(npu=npu)}):
            self.assertEqual(probe["remove_probe"](model), [{"full": 1.25}])
        self.assertFalse(hasattr(model, "_mix_probe"))

    def test_budget_profiles_require_separate_runs(self):
        for flags in (["--event-profile", "--graph"], ["--host-profile", "--event-profile"],
                      ["--mlp-graph", "--graph"], ["--chunk", "0"], ["--paged-graph"], ["--split-fia"], ["--fused-map"], ["--bf16-chunk"], ["--chunk-graph"], ["--first-distribution", "probe.npy"]):
            r = subprocess.run([sys.executable, str(PERF / "run_budget.py"),
                                "--model", "unused", "--mode", "bf16", *flags],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, r.stderr)

    def test_graph_comparison_excludes_settling_batch(self):
        check = runpy.run_path(str(PERF / "check_decode_graph.py"))["compare"]
        with tempfile.TemporaryDirectory() as tmp:
            graph, eager = [Path(tmp) / name for name in ("graph", "eager")]
            def write(path, capture, audit=False, corrupt=False, paged=False, stalled=False):
                with path.open("w") as f:
                    for i in range(-1, 4):
                        state = dict.fromkeys(["conv", "ssm", "key", "value"], "same")
                        if corrupt and i == 2:
                            state["key"] = "changed"
                        print("MIXGRAPH", json.dumps({"capture": int(capture), "replay": (min(i, 2) if stalled else i) + 2 if capture else 0, "eager": 3 * (i + 2),
                              "eligible": i + 2, "checks": [state] if audit else []}), file=f)
                        print("RESULT", json.dumps({"run": i, "batch": 1, "length": 320, "tokens": 1,
                              "mib": 8192, "chunk": 8192, "mode": "packed", "ids": [[i]],
                              "tps": 1000 if i < 1 else i, "paged_graph": paged, "mixed_graph": capture, "audit_state": audit}), file=f)
            write(graph, True)
            write(eager, False)
            result = check(graph, eager)
            self.assertEqual(result["steady_replays"], [1, 1, 1])
            self.assertEqual(result["tps"], [1, 2, 3])
            self.assertEqual(result["steady_eager"], [3, 3, 3])
            write(graph, True, paged=True)
            write(eager, True, paged=True, stalled=True)
            with self.assertRaisesRegex(ValueError, "Control graph"):
                check(graph, eager)
            write(eager, True)
            with self.assertRaisesRegex(ValueError, "Different graph"):
                check(graph, eager)
            write(graph, True, audit=True)
            write(eager, False, audit=True)
            self.assertEqual(check(graph, eager)["verified_steps"], 5)
            write(eager, False, audit=True, corrupt=True)
            with self.assertRaises(ValueError):
                check(graph, eager)

    def test_decode_variants_need_counters_in_every_steady_round(self):
        read = runpy.run_path(str(PERF / "check_decode_graph.py"))["read"]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run"
            for flag, counter in (("split_fia", "extra_calls"), ("fused_map", "map_updates")):
                lines = []
                for i in range(-1, 4):
                    row = {"run": i, "batch": 1, "tokens": 1, "mixed_graph": True, "ids": [[0]], flag: True}
                    lines.extend(["RESULT " + json.dumps(row), "MIXGRAPH " + json.dumps({counter: i + 1})])
                log.write_text("\n".join(lines))
                self.assertEqual(len(read(log)[0]), 5)
                lines[-1] = lines[-3]
                log.write_text("\n".join(lines))
                with self.assertRaisesRegex(ValueError, counter):
                    read(log)

    def test_steady_tail_requires_warm_graphs_and_both_replay_types(self):
        tail = runpy.run_path(str(PERF / "check_decode_graph.py"))["steady_tail"]
        stats = [dict(tail_capture=int(i > 0), tail_replay=i, replay=3 * i) for i in range(5)]
        self.assertEqual(tail(stats), [1, 1, 1])
        stats[-1]["tail_capture"] = 2
        with self.assertRaisesRegex(ValueError, "Tail capture"):
            tail(stats)
        stats[-1].update(tail_capture=1, tail_replay=3)
        with self.assertRaisesRegex(ValueError, "both full and tail"):
            tail(stats)
        stats[-1]["tail_replay"] = 6
        with self.assertRaisesRegex(ValueError, "both full and tail"):
            tail(stats)

    def test_dense_segments_are_not_full_graphs(self):
        pieces = runpy.run_path(str(PERF / "check_decode_graph.py"))["steady_pieces"]
        stats = [dict(piece_capture=32, piece_prefill=i, piece_mixed=3*i, eager=5*i) for i in range(5)]
        self.assertEqual(pieces(stats), {"prefill": [1]*3, "mixed": [3]*3, "fallback": [1]*3})
        for key, value in [("piece_capture", 31), ("piece_prefill", 3),
                           ("piece_mixed", 9), ("eager", 18)]:
            with self.assertRaises(ValueError):
                pieces(stats[:-1] + [{**stats[-1], key: value}])

    def test_chunk_counter_coverage(self):
        read = runpy.run_path(str(PERF / "check_decode_graph.py"))["read"]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run"
            row = {
                "run": -1,
                "bf16_chunk": True,
                "mixed_graph": True,
                "batch": 4,
                "tokens": 1,
                "length": 16,
                "chunk": 8,
                "ids": [[0]] * 4,
            }

            def write(current, history):
                stats = {"chunk_tokens": current, "history_tokens": history}
                log.write_text(
                    "RESULT " + json.dumps(row) + "\nMIXGRAPH " + json.dumps(stats)
                )

            write(48, 24)
            self.assertEqual(len(read(log)[0]), 1)
            for counts in ((47, 24), (48, 0)):
                write(*counts)
                with self.assertRaisesRegex(ValueError, "coverage"):
                    read(log)

    def test_prefill_fusion_counts_each_round(self):
        read = runpy.run_path(str(PERF / "check_decode_graph.py"))["read"]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run"
            row = dict(fused_prefill=True, batch=4, tokens=1, length=16, chunk=8, ids=[[0]] * 4)

            def record(run, current, history):
                stats = dict(prepared_tokens=current, restored_tokens=history)
                return "RESULT " + json.dumps(dict(row, run=run)) + "\nMIXGRAPH " + json.dumps(stats) + "\n"

            first = record(-1, 48, 24)
            log.write_text(first + record(0, 96, 48))
            self.assertEqual(len(read(log)[0]), 2)
            for current, history in ((95, 48), (96, 24)):
                log.write_text(first + record(0, current, history))
                with self.assertRaisesRegex(ValueError, "coverage"):
                    read(log)

    def test_crossover_rounds_and_independent_graphs(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            check = runpy.run_path(str(PERF / "check_crossover.py"))
        order = check["crossover_order"]
        summarize = check["summarize"]
        for reverse in (True, False):
            cycles = [order(i, 96, reverse) for i in (1, 2, 3)]
            self.assertTrue(all(len(set(column)) == 3 for column in zip(*cycles)))
            self.assertEqual(order(1, 512, reverse), order(2, 512, not reverse))
        calls = []
        counters = {}
        for tokens in (96, 512):
            for run in range(-1 if tokens == 96 else 0, 4):
                for name in order(run, tokens):
                    limit = 4 if run < 0 else tokens
                    ids = [[0] * limit for _ in range(8)]
                    if name == "bf16":
                        ids[0][3] = 1
                    rate = 1 if run <= 0 else 100 + (name == "fused")
                    row = dict(
                        mode="packed", nd=True, mixed_graph=True, paged_graph=True,
                        fused_map=True, length=16, chunk=8, mib=128, batch=8, tokens=limit,
                        run=run, ids=ids, crossover_path=name, fused_prefill=name == "fused",
                        packed_bf16=name == "bf16", split_fia=False, bf16_chunk=False,
                        interleave=False, chunk_graph=False, audit_state=False,
                        timing={"preemptions": 0}, seconds=8 * limit / rate, tps=rate,
                    )
                    state = counters.setdefault(name, dict(capture=1, replay=0, map_updates=0))
                    for field in ("replay", "map_updates"):
                        state[field] += limit - 1
                    if name == "fused":
                        state["prepared_tokens"] = state.get("prepared_tokens", 0) + 96
                        state["restored_tokens"] = state.get("restored_tokens", 0) + 48
                    calls.append((row, state.copy()))
        a, b = summarize(calls, [96, 512])
        self.assertEqual(a["comparison"]["base"]["exact"], [8]*3)
        self.assertEqual(b["comparison"]["bf16"]["first_diff"], [4]*3)
        self.assertEqual(b["comparison"]["bf16"]["ratio"], 1.01)
        self.assertEqual(b["medians"]["fused"], 101)
        for broken in (calls[:-1], calls[::-1], calls + calls[:1]):
            with self.assertRaises(ValueError):
                list(summarize(broken, [96, 512]))
        calls[-1][1]["replay"] -= 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            list(summarize(calls, [96, 512]))

    def test_crossover_keeps_original_forward(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            worker = runpy.run_path(str(PERF / "run_budget.py"))["BudgetWorker"]()
        model = SimpleNamespace(forward=object())
        original = model.forward
        worker.get_model = lambda: model
        def install(*args, **kwargs):
            self.assertIs(model.forward, original)
            worker._mixed_graph = SimpleNamespace(run=object())
            model.forward = worker._mixed_graph.run
        worker.install_mixed_graph = install
        worker.select_budget_path("fused", 8)
        fused = model.forward
        worker.select_budget_path("bf16", 8)
        self.assertIsNot(model.forward, fused)
        worker.select_budget_path("fused", 8)
        self.assertIs(model.forward, fused)

    def test_split_policy_stays_on_one_graph(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            code = runpy.run_path(str(PERF / "run_budget.py"))
        worker = code["BudgetWorker"]()
        model = SimpleNamespace(forward=object())
        worker.get_model = lambda: model
        seen = []

        def install(enabled, audit, bf16, paged, batch, **options):
            seen.append((bf16, options["fused_prefill"], options["split"]))
            worker._mixed_graph = SimpleNamespace(run=object())

        worker.install_mixed_graph = install
        for i in range(1, 4):
            for path in code["crossover_order"](i, 1024, False, True):
                worker.select_budget_path(path, 24, True)
        self.assertEqual(seen, [(False, True, False), (False, True, "int8"), (True, False, False)])

    def test_int8_split_excludes_tail_replays(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            code = runpy.run_path(str(PERF / "check_crossover.py"))
        entries = []
        for run in range(-1, 4):
            for name in code["crossover_order"](run, 96, False, True):
                split = name == "fused"
                tokens = 4 if run < 0 else 96
                row = dict(
                    mode="packed", nd=True, mixed_graph=True, paged_graph=True,
                    fused_map=True, length=16, chunk=8, mib=128, batch=24, tokens=tokens,
                    run=run, ids=[[0] * tokens] * 24, crossover_path=name,
                    fused_prefill=name != "bf16", packed_bf16=name == "bf16",
                    split_fia=split, int8_split=split, bf16_chunk=False, interleave=False,
                    chunk_graph=False, audit_state=False, timing={"preemptions": 0},
                    seconds=24, tps=tokens,
                )
                state = dict(capture=1, replay=95*(run+2), map_updates=95*(run+2),
                             tail_replay=47*(run+2))
                if name != "bf16":
                    state.update(prepared_tokens=288*(run+2), restored_tokens=8*(run+2))
                if split:
                    state["extra_calls"] = 8*48*(run+2)
                entries.append((row, state))
        result, = code["summarize"](entries, [96], int8_split=True)
        self.assertEqual(result["comparison"]["unsplit"]["exact"], [24]*3)
        entries[-2][1]["extra_calls"] = 8
        with self.assertRaisesRegex(ValueError, "split"):
            list(code["summarize"](entries, [96], int8_split=True))

    def test_teacher_forcing_is_separate_from_timing(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            read = runpy.run_path(str(PERF / "prefix_probe.py"))["read_prefix"]
        compare = runpy.run_path(str(PERF / "check_decode_graph.py"))["compare"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "control"
            row = dict(length=32768, chunk=16384, batch=16, tokens=1024, packed_bf16=True,
                       run=3, interleave=False, ids=[list(range(1024))] * 16)
            path.write_text("RESULT " + json.dumps(row))
            self.assertEqual(read(path)[0], list(range(770)))
            row["length"] = 16384
            path.write_text("RESULT " + json.dumps(row))
            with self.assertRaisesRegex(ValueError, "control"):
                read(path)
            row.update(run=-1, prefix_probe=True)
            path.write_text("RESULT " + json.dumps(row))
            with self.assertRaisesRegex(ValueError, "teacher forcing"):
                compare(path, path)

    def test_chunk_distribution(self):
        import numpy as np

        check = runpy.run_path(str(PERF / "check_chunk_distribution.py"))["compare"]
        ref = np.log(np.array([[0.75, 0.25]] * 4))
        test = ref.copy()
        test[1] = test[1, ::-1]
        result = check(ref, test)
        self.assertEqual(result["bf16"]["mean_kl"], 0)
        self.assertEqual(result["int8"]["same_top1"], 2)
        self.assertAlmostEqual(result["int8"]["mean_kl"], np.log(3) / 6)
        with self.assertRaises(ValueError):
            check(ref, test[:3])

    def test_budget_mix_and_timing(self):
        with patch.object(sys, "path", [str(PERF), *sys.path]):
            probe = runpy.run_path(str(PERF / "run_budget.py"))
        self.assertEqual(probe["context_limit"](16384, 1), 16388)
        self.assertEqual(probe["context_limit"](32768, 96), 32864)
        for interleave, expected in [(False, [0, 1, 2, 3]), (True, [0, 4, 8, 12])]:
            formats = [probe["precision"](i, 16, interleave) for i in range(16)]
            self.assertEqual([i for i, f in enumerate(formats) if f == "bf16"], expected)
            self.assertEqual(formats.count("int8"), 12)
        records = [SimpleNamespace(metrics=SimpleNamespace(
            queued_ts=0, scheduled_ts=1, first_token_ts=2, last_token_ts=end,
            num_preemptions=1)) for end in (3, 5)]
        self.assertEqual(probe["metrics"](records), dict(
            queue_ms=1000, prefill_ms=1000, decode_ms=2000, preemptions=2))
        with self.assertRaises(RuntimeError):
            probe["metrics"]([SimpleNamespace(metrics=None)])

    def test_short_sweep_and_original_schedule(self):
        workloads = runpy.run_path(str(PERF / "run_context_bench.py"))["workloads"]
        self.assertEqual(workloads(None), [(320, n, n, 3) for n in (4, 16, 32, 64)])
        for length in (16384, 32768):
            self.assertEqual(workloads(length), [(320, 16, 16, 1), (length, 2, 16, 1)])

    def test_context_windows_repeat_tokens_and_shift_each_request(self):
        prompts_for = runpy.run_path(str(PERF / "run_context_bench.py"))["prompts_for"]
        pool = list(range(100))
        for length in (320, 16384, 32768):
            batch = prompts_for(pool, length, 16)
            self.assertEqual(len(batch), 16)
            for i, row in enumerate(batch):
                tokens = row["prompt_token_ids"]
                self.assertEqual(len(tokens), length)
                self.assertEqual(tokens[0], (51 * i) % len(pool))
                self.assertEqual(tokens[-1], (51 * i + length - 1) % len(pool))
        with self.assertRaises(ValueError):
            prompts_for([], 320, 16)

    def test_committed_files_match_generator_and_mixed_ratios(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, str(PERF / "generate.py"), "--output-dir", directory],
                check=True,
            )
            generated = Path(directory)
            for name in (
                "custom-256.jsonl", "custom-1024.jsonl", "custom-2048.jsonl",
                "mixed-25.jsonl", "mixed-50.jsonl", "mixed-75.jsonl", "mixed-3way.jsonl",
                "prefix-share.jsonl", "burst-schedule.jsonl", "burst-schedule-3way.jsonl",
                "sharegpt-like.json", "manifest.json",
            ):
                self.assertEqual(
                    (generated / name).read_text(encoding="utf-8"),
                    (PERF / name).read_text(encoding="utf-8"),
                    name,
                )

        mixed = [json.loads(line) for line in (PERF / "mixed-50.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(mixed), 64)
        self.assertEqual(sum(row["kv_cache_precision"] == "int8" for row in mixed), 32)
        self.assertEqual(sum(row["kv_cache_precision"] == "bf16" for row in mixed), 32)
        self.assertTrue(all("prompt" in row and "output_tokens" in row for row in mixed))
        window = [row["kv_cache_precision"] for row in mixed[:4]]
        self.assertIn("bf16", window)
        self.assertIn("int8", window)
        self.assertNotEqual(mixed[0]["kv_cache_precision"], mixed[1]["kv_cache_precision"])

        three = [json.loads(line) for line in (PERF / "mixed-3way.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(three), 63)
        self.assertEqual({row["kv_cache_precision"] for row in three}, {"bf16", "int8", "int4"})
        self.assertEqual(sum(row["kv_cache_precision"] == "bf16" for row in three), 21)
        self.assertEqual([row["kv_cache_precision"] for row in three[:3]], ["bf16", "int8", "int4"])

        sharegpt = json.loads((PERF / "sharegpt-like.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sharegpt), 48)
        for item in sharegpt:
            speakers = [turn["from"] for turn in item["conversations"]]
            self.assertEqual(speakers[:2], ["human", "gpt"])

        custom = [json.loads(line) for line in (PERF / "custom-1024.jsonl").read_text().splitlines() if line]
        self.assertEqual(len(custom), 64)
        self.assertGreaterEqual(len(custom[0]["prompt"]), 1024)

        burst = [json.loads(line) for line in (PERF / "burst-schedule.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(burst), 64)
        self.assertEqual(sum(row["kv_cache_precision"] == "bf16" for row in burst), 32)
        self.assertEqual(sum(row["kv_cache_precision"] == "int8" for row in burst), 32)
        self.assertEqual([row["kv_cache_precision"] for row in burst[:4]], ["bf16", "int8", "bf16", "int8"])

        burst_3way = [json.loads(line) for line in (PERF / "burst-schedule-3way.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(burst_3way), 63)
        self.assertEqual([row["kv_cache_precision"] for row in burst_3way[:3]], ["bf16", "int8", "int4"])

    def test_runner_dry_run_loads_sharegpt_and_mixed_files(self):
        mixed = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"),
             "--dataset", str(PERF / "mixed-50.jsonl"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        mixed_report = json.loads(mixed.stdout)
        self.assertEqual(mixed_report["count"], 64)
        self.assertEqual(mixed_report["precisions"], {"bf16": 32, "int8": 32})

        sharegpt = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"),
             "--dataset", str(PERF / "sharegpt-like.json"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(sharegpt.stdout)["count"], 48)

        three = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"),
             "--dataset", str(PERF / "mixed-3way.jsonl"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(three.stdout)["precisions"], {"bf16": 21, "int8": 21, "int4": 21})

        overridden = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"), "--dataset", str(PERF / "mixed-50.jsonl"),
             "--model", "unused", "--dry-run", "--precision-override", "int4"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(overridden.stdout)["precisions"], {"int4": 64})

    def test_batch_sweep_dry_run_lists_batch_sizes_and_modes(self):
        sweep = subprocess.run(
            [sys.executable, str(PERF / "run_batch_sweep.py"),
             "--dataset", str(PERF / "mixed-3way.jsonl"), "--model", "unused",
             "--modes", "bf16,int8,int4,mixed", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        report = json.loads(sweep.stdout)
        self.assertEqual(report["batch_sizes"], [1, 2, 4, 8, 16, 24, 32])
        self.assertEqual(report["modes"], ["bf16", "int8", "int4", "mixed"])

        high = subprocess.run(
            [sys.executable, str(PERF / "run_batch_sweep.py"),
             "--dataset", str(PERF / "mixed-3way.jsonl"), "--model", "unused",
             "--batch-sizes", "24,32", "--modes", "bf16,int8", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(high.stdout)["batch_sizes"], [24, 32])


if __name__ == "__main__":
    unittest.main()
