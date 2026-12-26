# SWE-bench Verified（需要沙箱）

当前环境：**不能跑。**

官方集：Hugging Face `princeton-nlp/SWE-bench_Verified`（500 条）。在 **x86-64 沙箱 runner** 上：

```bash
# 只在沙箱 runner 执行
pip install datasets
python - <<'PY'
from datasets import load_dataset
rows = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
print(len(rows), rows[0]["instance_id"])
PY
```

首期不要上 500 条。连通性：一条官方参考 patch 必须过、一条空 patch 必须失败，再固定 30–50 条分仓 pilot。评测容器跑测试，模型只通过 HTTP 打 MixKV。
