"""Teacher-force the first 769 outputs of a recorded 16-request BF16 control."""

import hashlib
import json

from run_budget import BudgetWorker


def read_prefix(path):
    for line in path.read_text().splitlines():
        if not line.startswith("RESULT "):
            continue
        r = json.loads(line[7:])
        if r["run"] == 3 and r["tokens"] == 1024 and r["packed_bf16"]:
            if (r["length"], r["chunk"], r["batch"]) != (32768, 16384, 16) or r[
                "interleave"
            ]:
                raise ValueError("Expected the 32K batch-16 BF16 control")
            if len(r["ids"]) != 16 or any(len(x) != 1024 for x in r["ids"]):
                raise ValueError("Incomplete reference")
            return [x[:770] for x in r["ids"]]
    raise ValueError("No BF16 reference found")


def group_control():
    """In this dedicated diagnostic process, split full BF16 captures into 4+12."""
    import torch
    from vllm_ascend.attention import mixed_decode_graph as graph

    normal = graph.capture_fia

    def split(q, pages, scales, table, lens, low, tile, scale, enabled=False):
        if low or len(lens) != 16:
            return normal(q, pages, scales, table, lens, low, tile, scale, False)
        parts = []
        for start, end in ((0, 4), (4, 16)):
            parts.append(
                graph._capture(
                    q[start:end],
                    pages,
                    scales,
                    table[start:end],
                    lens[start:end],
                    low,
                    tile,
                    scale,
                    (False, start, end),
                )
            )
        return torch.cat(parts)

    graph.capture_fia = split
    graph.fia_width = lambda low, count, *args: 4 if not low and count == 16 else count


def early_control(counts):
    """Split the eager BF16 decode rows during staggered prefill in this diagnostic only."""
    import torch
    from vllm_ascend.attention import experimental_nd

    npu = experimental_nd.npu

    class EagerControl:
        def __getattr__(self, name):
            return getattr(npu, name)

        def npu_fused_infer_attention_score(self, query, key, value, **opts):
            total = query.shape[0]
            if (
                opts.get("input_layout") != "TND"
                or "block_table" not in opts
                or total <= 4
            ):
                return npu.npu_fused_infer_attention_score(query, key, value, **opts)
            parts = []
            for start, end in ((0, 4), (4, total)):
                kwargs = opts.copy()
                kwargs.update(
                    block_table=opts["block_table"][start:end],
                    actual_seq_lengths_kv=opts["actual_seq_lengths_kv"][start:end],
                    actual_seq_lengths=list(range(1, end - start + 1)),
                )
                parts.append(
                    npu.npu_fused_infer_attention_score(
                        query[start:end], key, value, **kwargs
                    )[0]
                )
            counts["early_calls"] = counts.get("early_calls", 0) + 1
            return torch.cat(parts), None

    experimental_nd.npu = EagerControl()


class PrefixWorker(BudgetWorker):
    def install_prefix(self, reference, regroup, early=False):
        import torch

        runner = self.model_runner
        if early:
            early_control(self._mixed_graph.counts)
        if regroup:
            group_control()
            self._mixed_graph.split_fia = True
        original = runner.sample
        compute = runner.model_state.compute_sample_logits
        trace = []
        self._prefix_trace = trace
        self._forced = [0] * 16

        def sample(hidden_states, input_batch, grammar_output):
            ids = [int(r.split("-")[0]) % 16 for r in input_batch.req_ids]
            positions = [x - 32768 for x in input_batch.seq_lens[: len(ids)].tolist()]
            first = ids.index(0) if 0 in ids else None
            if first is not None and positions[first] >= 0:
                step = positions[first]
                if step != len(trace):
                    raise ValueError("Unexpected token order")

                def inspect(hidden):
                    logits = compute(hidden)
                    vec = (
                        hidden[first]
                        .contiguous()
                        .view(torch.uint8)
                        .cpu()
                        .numpy()
                        .tobytes()
                    )
                    record = {"hidden": hashlib.sha256(vec).hexdigest(), "row": first}
                    if step == 769:
                        scores = logits[first].float().cpu()
                        values, indices = scores.topk(2)
                        record.update(
                            top=indices.tolist(),
                            scores=values.tolist(),
                            reference=float(scores[reference[0][step]]),
                        )
                    trace.append(record)
                    return logits

                runner.model_state.compute_sample_logits = inspect
            try:
                result = original(hidden_states, input_batch, grammar_output)
            finally:
                runner.model_state.compute_sample_logits = compute
            sampled = result[0].sampled_token_ids
            if sampled.shape != (len(ids), 1):
                raise ValueError("Expected one sampled token per request")
            if first is not None and positions[first] >= 0:
                trace[-1]["greedy"] = int(sampled[first, 0])
            for j, (i, pos) in enumerate(zip(ids, positions, strict=True)):
                if 0 <= pos < 769:
                    if self._forced[i] != pos:
                        raise ValueError("Prefix offset mismatch")
                    sampled[j, 0] = reference[i][pos]
                    self._forced[i] += 1
            return result

        runner.sample = sample

    def prefix_trace(self):
        if self._forced != [769] * 16 or len(self._prefix_trace) != 770:
            raise ValueError("Incomplete teacher forcing")
        return self._prefix_trace
