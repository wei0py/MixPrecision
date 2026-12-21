"""Rebuild the offline fixture and both WiseMLOps archives using only stdlib."""
import argparse
import json
import random
import zipfile
from pathlib import Path

from algorithm.runtime import RUNTIME_NAME, site_is_complete, wheels_in

base = Path(__file__).resolve().parent
data = base / "dataset"
algo = base / "algorithm"


def generate():
    rows = [json.loads(line) for line in (data / "original12.jsonl").read_text().splitlines()]
    rng = random.Random(20261221)

    def add(task, family, prompt, expected):
        rows.append(dict(id=len(rows)+1, task=task, family=family,
                         risk="low" if task == "classify" else "high",
                         prompt=prompt, expected=str(expected)))

    # Equivalent context sizes in both pools. The marker moves front -> middle -> end.
    for i, size in enumerate([16, 16, 48, 48, 96, 96]):
        pos = [0, size-1, size//2][i % 3]
        codes = rng.sample(range(100000, 1000000), size)
        context = "\n".join(f"站点{n:03d} 编码{c}" for n,c in enumerate(codes))
        question = f"根据记录，站点{pos:03d}的编码是多少？只输出六位数字。"
        add("niah", "RULER-NIAH", context+"\n"+question, codes[pos])
        for j, threshold in enumerate([400000, 700000]):
            # Select a value on the intended side, so both labels occur equally often.
            above = (i+j) % 2 == 0
            idx = next(n for n,c in enumerate(codes) if (c >= threshold) == above)
            add("classify", "threshold", context+f"\n站点{idx:03d}编码大于等于{threshold}则为甲，否则为乙。只输出甲或乙。",
                "甲" if above else "乙")
        keys = rng.sample(range(100,999), size+1)
        chain = [f"x{keys[0]}={codes[0]}"]
        depth = 2+i
        for k in range(1,size):
            if k <= depth:
                chain.append(f"x{keys[k]}=x{keys[k-1]}")
            else:
                chain.append(f"x{keys[k]}={codes[k]}")
        tail = chain[depth+1:]
        for k,line in enumerate(chain[:depth+1]):
            tail.insert(k*len(tail)//(depth+1), line)
        add("variable_tracking","RULER-VT", "各行是变量等式。\n"+"\n".join(tail)
            +f"\nx{keys[depth]}的值是多少？只输出数字。", codes[0])

    for question, answer in [
        ("仓库有8箱笔，每箱24支。送出37支后又收到15支，现有几支？",8*24-37+15),
        ("一辆车先以每小时65公里行驶2小时，再以每小时45公里行驶3小时。共行驶多少公里？",65*2+45*3),
        ("一本书原价80元，打八折。买3本后用掉一张20元券，实付多少元？",80*8//10*3-20),
        ("花店有150朵花，卖出五分之二，余下的每6朵扎成一束，能扎多少束？",150*3//5//6),
        ("小明每天读12页，读了5天后还剩36页。这本书有多少页？",12*5+36),
        ("甲每小时生产18件，乙每小时生产22件。两人共同工作4小时，其中8件不合格，合格几件？",(18+22)*4-8),
    ]:
        add("arithmetic","GSM8K",question+"只输出最终整数，不写单位或过程。",answer)
    for q, options, answer in [
        ("下列哪项是国际单位制的力的单位？","焦耳 牛顿 瓦特 帕斯卡","B"),
        ("地球大气中体积分数最高的气体是？","氧气 氩气 二氧化碳 氮气","D"),
        ("在有序数组上二分查找的最坏时间复杂度为？","O(1) O(n) O(log₂n) O(n²)","C"),
        ("真核细胞中，氧化磷酸化主要发生在哪个结构？","线粒体内膜 核膜 高尔基体 溶酶体","A"),
        ("其他条件不变，供给曲线不变且向右上倾斜，需求曲线右移将如何改变均衡价格？","下降 不变 上升 降为零","C"),
        ("两个独立事件概率分别为0.4和0.5，两者同时发生的概率是？","0.9 0.2 0.1 0.45","B"),
    ]:
        add("mcq","MMLU",q+"\n"+"\n".join(f"{k}. {v}" for k,v in zip("ABCD",options.split()))
            +"\n只输出一个正确选项字母。",answer)
    return rows


def archive_files(path, folder, files):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(folder))


def build_runtime_dataset():
    runtime = data / RUNTIME_NAME
    site = runtime / "site-packages"
    if site_is_complete(site):
        payload = sorted(path for path in site.rglob("*")
                         if path.is_file() and "__pycache__" not in path.parts)
    else:
        payload = wheels_in(runtime)
    files = [data / name for name in ("smoke.jsonl", "original12.jsonl", "SOURCES.md")]
    files.extend([runtime / "README.md", *payload])
    output = base / "dataset-runtime.zip"
    pending = output.with_suffix(".zip.tmp")
    try:
        archive_files(pending, data, files)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-runtime", action="store_true",
                        help="构建可上传平台的 dataset-runtime.zip")
    args = parser.parse_args()
    if args.with_runtime:
        try:
            build_runtime_dataset()
        except (OSError, ValueError) as error:
            parser.error(str(error))
        raise SystemExit(0)

    rows = generate()
    content = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode()
    for folder in (data, algo):
        (folder / "smoke.jsonl").write_bytes(content)
    for name, folder, files in [
        ("algorithm", algo, ["start.sh","runtime.py","main.py","runner.py","preflight.py","inventory.py",
                             "evaluate.py","run.sh","smoke.jsonl","Dockerfile"]),
        ("dataset", data, ["smoke.jsonl","original12.jsonl","SOURCES.md","vllm_runtime/README.md"]),
    ]:
        archive_files(base / (name+".zip"), folder, [folder / file for file in files])
    print(len(rows), "samples")
