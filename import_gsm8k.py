"""Optional on a networked machine: append actual OpenAI GSM8K test rows."""
import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"


def convert(raw, count):
    source = raw.decode("utf-8").splitlines()
    if not 1 <= count <= len(source):
        raise ValueError("count 超过数据范围")
    rows = []
    for i, line in enumerate(source[:count]):
        item = json.loads(line)
        _, delim, answer = item["answer"].rpartition("####")
        value = answer.strip().replace(",", "")
        if not delim or not re.fullmatch(r"-?\d+(?:\.\d+)?", value):
            raise ValueError(f"GSM8K 第 {i+1} 行答案不是数值")
        rows.append(dict(id=f"gsm8k-test-{i}", task="gsm8k_official", risk="high",
                         prompt=item["question"]+"\nReturn only the final number without units or commas.",
                         expected=value, source=URL, source_index=i))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, help="已经下载的官方 test.jsonl")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("extended.jsonl"))
    args = parser.parse_args()
    if args.file:
        raw = args.file.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=45) as response:
            raw = response.read()
    rows = convert(raw, args.count)
    original = (Path(__file__).parent / "dataset/smoke.jsonl").read_text()
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(original)
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    print(args.out, len(rows), "source SHA256", hashlib.sha256(raw).hexdigest())
