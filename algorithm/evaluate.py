import json
import sys
import time
import urllib.request
from pathlib import Path


def route(item):
    return 4 if item["risk"] == "low" and item["task"] == "classify" else 8


def infer(item, bits):
    payload = dict(model="qwen", temperature=0, max_tokens=32,
                   messages=[dict(role="user", content=item["prompt"])])
    request = urllib.request.Request(
        f"http://127.0.0.1:{8000 + bits}/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        answer = json.load(response)["choices"][0]["message"]["content"].strip()
    return dict(id=item["id"], bits=bits, answer=answer, correct=answer == item["expected"],
                seconds=round(time.perf_counter() - start, 4))


def main(data, out, mode):
    items = [json.loads(line) for line in Path(data).read_text().splitlines() if line.strip()]
    for policy in (["4", "8", "route"] if mode == "dual" else [mode]):
        hits = 0
        fixed_bits = {"4": 4, "8": 8, "baseline": 16}.get(policy)
        with (Path(out) / f"{policy}.jsonl").open("w") as stream:
            for item in items:
                bits = route(item) if fixed_bits is None else fixed_bits
                result = infer(item, bits)
                print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
                hits += result["correct"]
        print(f"{policy}: {hits}/{len(items)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
