import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithm"))
import runner
from evaluate import load_items, route


class TestJob(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        with zipfile.ZipFile(ROOT / "algorithm.zip") as z:
            z.extractall(self.work)
            for n in z.namelist():
                self.assertEqual(z.read(n), (ROOT / "algorithm" / n).read_bytes())
        (self.work / "config.json").write_text('{"model_type":"qwen3_5_moe"}')
        exe = self.work / "vllm"
        exe.write_text("""#!/bin/bash
if [[ $1 == --version ]]; then echo 'vLLM 0.28.0'; exit 0; fi
if [[ $1 == serve && $2 == --help=all ]]; then
  echo '--dtype --enforce-eager --gpu-memory-utilization --host --kv-cache-dtype --max-model-len --max-num-seqs --no-enable-prefix-caching --port --served-model-name --tensor-parallel-size --language-model-only int4_per_token_head int8_per_token_head'
  exit 0
fi
echo "$ASCEND_RT_VISIBLE_DEVICES" >> devices
while [[ $1 != --kv-cache-dtype ]]; do shift; done
dtype=$2
requested=$dtype
echo "--kv-cache-dtype $dtype"
[[ $dtype == auto ]] && dtype=bfloat16
if [[ $CASE != unknown ]]; then
  echo "Using ASCEND attention backend"
  echo "effective_kv_cache_dtype=$dtype"
fi
if [[ $CASE == fallback && $dtype == int4* ]]; then echo 'KV cache falling back to BF16'; fi
if [[ $CASE == crash && $dtype == int8* ]]; then exit 3; fi
if [[ $CASE == abort || $CASE == registry_abort ]]; then
  ulimit -c 0
  echo 'mock NPU runtime initialization error' >&2
  if [[ $CASE == registry_abort ]]; then
    [[ $PYTHONFAULTHANDLER == 1 ]] || exit 3
    echo 'Error in inspecting model architecture Qwen3_5MoeForConditionalGeneration' >&2
    echo 'corrupted size vs. prev_size' >&2
  fi
  kill -ABRT $$
fi
: > "ready_$requested"
exec sleep 60
""")
        exe.chmod(0o755)
        (self.work / "sitecustomize.py").write_text("""
import urllib.request,io,os,json
import socket
socket.socket.bind=lambda self,address:None
answers={i['prompt']:i['expected'] for i in map(json.loads,open('smoke.jsonl'))}
def fake(req,timeout):
 if isinstance(req,str):
  port=req.rsplit(':',1)[1].split('/')[0]
  dtype={'8004':'int4_per_token_head','8008':'int8_per_token_head','8016':'auto'}[port]
  if not os.path.exists('ready_'+dtype): raise ConnectionError('server not ready')
  return io.BytesIO()
 case=os.environ['CASE']
 if case=='fail' and ':8016/' not in req.full_url: raise ValueError('simulated failure')
 msg=json.loads(req.data)
 assert not msg['chat_template_kwargs']['enable_thinking']
 text=answers.get(msg['messages'][0]['content'],'OK')
 if case=='empty': text=''
 if case=='wrong': text='wrong'
 result=dict(choices=[dict(message=dict(content=text),finish_reason='length' if case=='length' else 'stop')])
 return io.BytesIO(json.dumps(result).encode())
urllib.request.urlopen=fake
""")

    def job(self, case, *args, ids="0,1,2,3,4,5,6,7"):
        return self.run_job(case, [
            "--mode", "experiment", "--backend", "ascend", "--model-dir", ".",
            "--tensor-parallel-size", "4", "--output-dir", "out",
            "--dataset", "smoke.jsonl", "--log-dir", "logs", *args,
        ], ids)

    def run_job(self, case, args, ids="0,1,2,3,4,5,6,7"):
        for marker in self.work.glob("ready_*"):
            marker.unlink()
        env=dict(os.environ, PATH=str(self.work)+":"+os.environ["PATH"],
                 PYTHONPATH=str(self.work), ASCEND_RT_VISIBLE_DEVICES=ids, CASE=case)
        proc=subprocess.run([sys.executable, "main.py", *args],
                            cwd=self.work,env=env,capture_output=True,timeout=20)
        self.assertIn(proc.returncode,(0,1),proc.stderr)
        path=max((self.work/"out").glob("*/report.json"),key=lambda x:x.stat().st_mtime_ns)
        return proc.returncode,json.loads(path.read_text())

    def setup_preflight_stubs(self):
        (self.work / "torch.py").write_text("""
from types import SimpleNamespace
import os
version = SimpleNamespace(cuda=None)
npu = SimpleNamespace(device_count=lambda: 0 if os.getenv("CASE") == "no_devices" else 4,
                      get_device_name=lambda i: f"mock-npu-{i}")
bfloat16 = "bf16"
class Tensor:
    def __add__(self, other):
        return self
    def item(self):
        return 2.0
def ones(size, dtype, device):
    assert (size, dtype, device) == (1, "bf16", "npu:0")
    return Tensor()
""")
        (self.work / "torch_npu.py").touch()
        # The executable occupies this name in the working directory. Put modules on PYTHONPATH.
        self.modules = self.work / "modules"
        self.modules.mkdir()
        package = self.modules / "vllm"
        (package / "engine").mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "platforms.py").write_text(
            "from types import SimpleNamespace\ncurrent_platform = SimpleNamespace(device_type='npu')\n")
        (package / "engine/arg_utils.py").write_text("""
import os
import resource
import signal
from types import SimpleNamespace
class EngineArgs:
    def __init__(self, model, dtype, max_model_len, trust_remote_code, language_model_only):
        assert dtype == "bfloat16" and trust_remote_code is False and language_model_only is True
        self.max_model_len = max_model_len
    def create_model_config(self):
        if os.environ["CASE"] == "registry_abort":
            assert os.environ["PYTHONFAULTHANDLER"] == "1"
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            print("mock model registry abort", flush=True)
            os.kill(os.getpid(), signal.SIGABRT)
        return SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen3_5MoeForConditionalGeneration"]),
                               max_model_len=self.max_model_len)
""")

    def run_check(self, case, *args):
        env = dict(os.environ, PATH=str(self.work) + ":" + os.environ["PATH"],
                   PYTHONPATH=f"{self.work}:{self.modules}", CASE=case,
                   ASCEND_RT_VISIBLE_DEVICES="0,1,2,3")
        for key in ("MODEL", "omni_rl_data_zck"):
            env.pop(key, None)
        proc = subprocess.run(
            [sys.executable, "main.py", "mode=check", "backend=ascend", "OUTPUT_DIR=out", *args],
            cwd=self.work, env=env, capture_output=True, timeout=30,
        )
        self.assertIn(proc.returncode, (0, 1), proc.stderr.decode())
        return proc.returncode, json.loads((self.work / "out/env-check.json").read_text())

    def test_preflight_report(self):
        self.setup_preflight_stubs()
        rc, report = self.run_check("ok")
        self.assertEqual((rc, report["status"], report["baseline_ready"]), (0, "environment_only", False))
        self.assertEqual(report["checks"]["serve_help"]["advertised_kv_dtypes"],
                         ["int4_per_token_head", "int8_per_token_head"])
        self.assertIsNone(report["bf16_generation_passed"])
        rc, report = self.run_check("ok", "omni_rl_data_zck=.")
        self.assertEqual((rc, report["status"]), (0, "model_config_passed"))
        self.assertTrue(report["baseline_ready"])
        rc, report = self.run_check("ok", "omni_rl_data_zck=.", "check_inference=true", "tensor_parallel_size=4")
        self.assertEqual((rc, report["status"]), (0, "bf16_generation_passed"))
        self.assertTrue(report["bf16_generation_passed"])

    def test_custom_model_asset_subpath(self):
        self.setup_preflight_stubs()
        root = self.work / "mount with spaces"
        model = root / "Model_HF" / "Qwen3.5-4B"
        model.mkdir(parents=True)
        (model / "config.json").write_text('{"model_type":"qwen3_5"}')
        mount = f"zkl_wulan={root}"
        rc, report = self.run_check(
            "ok", "model_asset_arg=zkl_wulan", "model_subpath=/Model_HF/Qwen3.5-4B", mount,
        )
        self.assertEqual((rc, report["status"]), (0, "model_config_passed"))
        self.assertEqual(report["model"], str(model.resolve()))
        self.assertEqual(report["model_config_summary"]["model_type"], "qwen3_5")
        rc, report = self.run_check(
            "ok", "model_asset_arg=zkl_wulan", "model_subpath=/Model_HF/no-model", mount,
        )
        self.assertEqual(rc, 1)
        self.assertIn(str(root / "Model_HF" / "no-model"), report["checks"]["model_config"]["error"])

    def test_extra_wisemlops_assets_do_not_change_selected_model(self):
        self.setup_preflight_stubs()
        root = self.work / "second-asset"
        model = root / "Model_HF" / "Qwen3.5-4B"
        model.mkdir(parents=True)
        (model / "config.json").write_text('{"model_type":"qwen3_5"}')
        rc, report = self.run_check(
            "ok", "model_asset_arg=zkl_wulan", "model_subpath=/Model_HF/Qwen3.5-4B",
            "zkl_wulan", str(root), "--omni_rl_data_zck", ".",
            "sys_jupyter_lab_enable", "additional_data", "/opt/huawei/dataset/additional_data",
        )
        self.assertEqual((rc, report["model"]), (0, str(model.resolve())))
        self.assertEqual(report["ignored_asset_args"], ["additional_data", "omni_rl_data_zck"])
        rc, report = self.run_check(
            "ok", "omni_rl_data_zck=.", f"zkl_wulan={root}",
            "--other_data=/opt/huawei/dataset/other_data.zip",
        )
        self.assertEqual((rc, report["model"]), (0, str(self.work.resolve())))
        self.assertEqual(report["ignored_asset_args"], ["other_data", "zkl_wulan"])

    def test_misspelled_non_asset_option_is_rejected(self):
        proc = subprocess.run(
            [sys.executable, "main.py", "mode=check", "model_dr=/opt/huawei/dataset/zkl_wulan"],
            cwd=self.work, text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unrecognized arguments: model_dr", proc.stderr)

    def test_model_subpath_needs_selected_asset(self):
        self.setup_preflight_stubs()
        from unittest.mock import patch
        with patch.dict(os.environ, {"zkl_wulan": ""}):
            rc, report = self.run_check(
                "ok", "model_asset_arg=zkl_wulan", "model_subpath=Model_HF/Qwen3.5-4B",
            )
        self.assertEqual((rc, report["status"]), (1, "failed"))
        self.assertIn("zkl_wulan", report["checks"]["model_config"]["error"])

    def test_image_inventory_survives_model_abort(self):
        self.setup_preflight_stubs()
        cann = self.work / "cann"
        cann.mkdir()
        version_file = cann / "ascend_toolkit_install.info"
        version_file.write_text("package_name=Ascend-cann-toolkit\nversion=9.1.0\n")
        smi = self.work / "npu-smi"
        smi.write_text("#!/bin/sh\nprintf 'npu-smi Version: 25.5.1\\nProcess id: 123\\n'\n")
        smi.chmod(0o755)
        for name, version in (("vllm", "0.28.0"), ("vllm_ascend", "0.19.1")):
            dist = self.modules / f"{name}-{version}.dist-info"
            dist.mkdir()
            requirements = "Requires-Dist: vllm (==0.28.0)\n" if name == "vllm_ascend" else ""
            (dist / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{requirements}")
            (dist / "WHEEL").write_text("Wheel-Version: 1.0\nTag: cp312-cp312-manylinux_2_28_aarch64\n")
        from unittest.mock import patch
        with patch.dict(os.environ, {"ASCEND_HOME_PATH": str(cann)}):
            rc, report = self.run_check("registry_abort", "omni_rl_data_zck=.", "image_label=a3_test")
        self.assertEqual((rc, report["status"], report["image_label"]), (1, "failed", "a3_test"))
        self.assertEqual(report["packages"]["vllm"]["version"], "0.28.0")
        self.assertEqual(report["packages"]["vllm-ascend"]["wheel_tags"],
                         ["cp312-cp312-manylinux_2_28_aarch64"])
        self.assertEqual(report["ascend"]["version_files"][str(version_file.resolve())]["version"], "9.1.0")
        self.assertIn("25.5.1", report["ascend"]["npu_smi_summary"])
        self.assertNotIn("Process id", report["ascend"]["npu_smi_summary"])
        self.assertIn("python_soabi", report["system"])
        self.assertIn("loaded_libraries", report["active_runtime"])
        self.assertEqual(report["model_config_summary"]["model_type"], "qwen3_5_moe")
        entries = report["declared_stack_requirements"].get("entries", [])
        if report["declared_stack_requirements"]["status"] != "unavailable":
            self.assertTrue(any(row["package"] == "vllm" and row["matches"] for row in entries))

    def test_preflight_preserves_native_failures(self):
        self.setup_preflight_stubs()
        rc, report = self.run_check("registry_abort", "omni_rl_data_zck=.", "check_inference=true")
        self.assertEqual((rc, report["status"]), (1, "failed"))
        self.assertTrue(report["environment_ready"])
        self.assertEqual(report["checks"]["model_config"]["returncode"], -signal.SIGABRT)
        self.assertIn("mock model registry abort", report["checks"]["model_config"]["tail"])
        self.assertEqual(report["checks"]["bf16_generation"]["status"], "skipped")
        rc, report = self.run_check("no_devices")
        self.assertEqual((rc, report["environment_ready"]), (1, False))
        self.assertIn("没有可见设备", report["checks"]["accelerator"]["tail"])

    def create_runtime_bundle(self):
        package = self.modules / "vllm"
        cli = package / "entrypoints/cli"
        cli.mkdir(parents=True)
        (cli / "main.py").write_text("""
import sys
if sys.argv[1:] == ["--version"]:
    print("asset vLLM")
elif sys.argv[1:] == ["serve", "--help=all"]:
    print("--dtype --enforce-eager --gpu-memory-utilization --host --kv-cache-dtype --max-model-len --max-num-seqs --no-enable-prefix-caching --port --served-model-name --tensor-parallel-size --language-model-only")
else:
    raise SystemExit(2)
""")
        extension = self.modules / "vllm_ascend"
        extension.mkdir()
        (extension / "__init__.py").touch()
        archive = self.work / "dataset-runtime.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            for dist, folder in (("vllm", package), ("vllm_ascend", extension)):
                filename = self.work / f"{dist}-0.0.1-py3-none-any.whl"
                with zipfile.ZipFile(filename, "w") as wheel:
                    names = []
                    for file in folder.rglob("*.py"):
                        member = file.relative_to(self.modules).as_posix()
                        wheel.write(file, member)
                        names.append(member)
                    info = f"{dist}-0.0.1.dist-info"
                    wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
                    wheel.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {dist}\nVersion: 0.0.1\n")
                    names.extend([f"{info}/WHEEL", f"{info}/METADATA", f"{info}/RECORD"])
                    wheel.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in names))
                bundle.write(filename, f"vllm_runtime/wheelhouse/{filename.name}")
            bundle.write(self.work / "smoke.jsonl", "smoke.jsonl")
        return archive

    def run_runtime_check(self, *args):
        temp = self.work / "runtime-temp"
        temp.mkdir(exist_ok=True)
        env = dict(os.environ, PATH=str(self.work) + ":" + os.environ["PATH"],
                   PYTHONPATH=os.pathsep.join(filter(None, (str(self.work), os.environ.get("PYTHONPATH")))),
                   CASE="ok", TMPDIR=str(temp))
        proc = subprocess.run(
            ["bash", "start.sh", "mode=check", "backend=ascend", "model_dir=.",
             "OUTPUT_DIR=out", "LOG_DIR=logs", *args],
            cwd=self.work, env=env, text=True, capture_output=True, timeout=35,
        )
        self.assertEqual(list(temp.iterdir()), [], proc.stdout + proc.stderr)
        return proc, json.loads((self.work / "out/env-check.json").read_text())

    def test_bash_entry_uses_uploaded_runtime(self):
        self.setup_preflight_stubs()
        bundle = self.create_runtime_bundle()
        proc, report = self.run_runtime_check(f"runtime_dir={bundle}")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(report["status"], "model_config_passed", report)
        self.assertEqual(report["vllm_version"], "0.0.1")
        self.assertEqual(report["runtime_overlay"]["source"], str(bundle.resolve()))
        self.assertEqual(set(report["runtime_overlay"]["module_origins"]), {"vllm", "vllm_ascend"})
        log = Path(report["checks"]["cli_version"]["log"]).read_text()
        self.assertIn("asset vLLM", log)
        self.assertFalse((self.work / "devices").exists())

    def test_bash_entry_can_check_image_without_runtime_asset(self):
        self.setup_preflight_stubs()
        from unittest.mock import patch
        with patch.dict(os.environ, {"PYTHONPATH": str(self.modules)}):
            proc, report = self.run_runtime_check("runtime_source=image")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(report["runtime_source"], "image")
        self.assertEqual(report["status"], "model_config_passed")
        self.assertNotIn("runtime_overlay", report)

    def test_bash_entry_rejects_missing_runtime(self):
        proc, report = self.run_runtime_check(f'runtime_dir={self.work / "missing"}')
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("不可读取", report["checks"]["runtime_overlay"]["error"])
        self.assertFalse((self.work / "devices").exists())

    def test_wisemlops_underscore_arguments(self):
        rc, report = self.run_job("unknown", [
            "mode=experiment", "backend", "ascend", "tensor_parallel_size=4",
            "--max_model_len", "4096", "omni_rl_data_zck=.", "OUTPUT_DIR=out",
            "LOG_DIR=logs", "--probe_only=true", "strict=false", "sys_hyper_job=false",
        ])
        self.assertEqual((rc, report["status"], report["accepted"]), (0, "probe_only", False))
        self.assertEqual(report["tensor_parallel_size"], 4)
        self.assertEqual(report["max_model_len"], 4096)
        self.assertIn("route", report["policies"])

    def test_full(self):
        rc,r=self.job("ok","--strict")
        self.assertEqual(rc,0,r)
        self.assertTrue(r["accepted"])
        self.assertEqual((self.work/"devices").read_text().splitlines(),["0,1,2,3"]*2+["4,5,6,7"])
        self.assertEqual(r["policies"]["route"]["requests_by_bits"],{"4":18,"8":30})
        self.assertTrue(all(v["correct"]==48 for v in r["policies"].values()))

    def test_bad_outputs(self):
        for case in ["empty","length","wrong","fail","crash","fallback"]:
            with self.subTest(case=case):
                rc,r=self.job(case,"--probe-only","--min-exact-match","0.1")
                self.assertEqual(rc,1,r)
                self.assertFalse(r["accepted"])
                self.assertEqual(r["stages"]["route"],"skipped_kv_probe")
                if case=="fallback":
                    self.assertEqual(r["verification"]["4"]["verification_status"],"mismatch")

    def test_startup_abort_diagnostics(self):
        rc, report = self.job("abort", "--probe-only")
        self.assertEqual(rc, 1)
        self.assertIn("SIGABRT", report["errors"]["baseline"])
        baseline = report["startup_diagnostics"]["baseline"]
        self.assertEqual(baseline["returncode"], -signal.SIGABRT)
        self.assertIn("mock NPU runtime initialization error", baseline["tail"])

    def test_experiment_stops_after_baseline_registry_abort(self):
        rc, report = self.job("registry_abort", "--probe-only")
        self.assertEqual(rc, 1)
        self.assertEqual(report["startup_diagnostics"]["baseline"]["failure_kind"], "model_registry_abort")
        self.assertEqual(report["stages"], {
            "baseline": "startup_failed", "4": "skipped_model_registry_abort",
            "8": "skipped_model_registry_abort", "route": "skipped_model_registry_abort",
        })
        self.assertEqual((self.work / "devices").read_text().splitlines(), ["0,1,2,3"])

    def test_no_runtime_evidence(self):
        rc,r=self.job("unknown")
        self.assertEqual(rc,1)
        self.assertEqual(r["stages"]["route"],"skipped_kv_probe")
        rc,r=self.job("unknown","--probe-only")
        self.assertEqual((rc,r["status"],r["accepted"]),(0,"probe_only",False))
        self.assertIn("route",r["policies"])

    def test_device_lists(self):
        for raw in ["0,1,2,3,0,1,2,3","0,1,2","0,1,,2,3","0,1,2,03"]:
            with self.assertRaises(ValueError):
                runner.groups(raw,4,True)
        rc,r=self.job("ok",ids="0,1,2,3,0,1,2,3")
        self.assertEqual(rc,1)
        self.assertFalse((self.work/"devices").exists())
        rc,r=self.job("ok","--probe-only",ids=" 0, 1, 2, 3 ")
        self.assertEqual(rc,0,r)
        self.assertEqual(r["stages"]["route"],"skipped_device_layout")
        self.assertFalse(r["accepted"])

    def test_log_evidence(self):
        log = self.work / "check.log"
        for text, expected in [
            ("--kv-cache-dtype int4_per_token_head", "unverified"),
            ("Using ASCEND attention backend\nkv_cache_dtype=int4_per_token_head","unverified"),
            ("effective_kv_cache_dtype=int4_per_token_head","unverified"),
            ("active KV cache dtype: bfloat16", "mismatch"),
            ("active KV cache dtype: int4_per_token_head\nUsing ASCEND attention backend","verified"),
            ("active KV cache dtype: int4_per_token_head\nUsing ASCEND attention backend\nint4_per_token_head not supported","mismatch")]:
            log.write_text(text)
            self.assertEqual(runner.evidence(log,"4")["verification_status"],expected)

    def test_forced_cleanup(self):
        p=subprocess.Popen([sys.executable,"-u","-c",
            "import time,signal;signal.signal(signal.SIGTERM,signal.SIG_IGN);print(1);time.sleep(60)"],
            start_new_session=True,stdout=subprocess.PIPE)
        with p:
            self.assertTrue(p.stdout.readline())
            runner.stop(p,.15)
            self.assertEqual(p.returncode,-signal.SIGKILL)

    def test_dataset(self):
        rows=load_items(ROOT/"dataset.zip")
        self.assertEqual(rows,load_items(self.work/"smoke.jsonl"))
        self.assertEqual(sum(route(r)==4 for r in rows),18)
        for r in rows[12:]:
            q=r["prompt"]
            if r["task"]=="variable_tracking":
                pairs=dict(re.findall(r"(x\d+)=(x?\d+)",q))
                v=q.splitlines()[-1][:4]
                while v.startswith("x"):
                    v=pairs[v]
                self.assertEqual(v,r["expected"])
            if r["task"] in ("niah","classify"):
                values=dict(re.findall(r"站点(\d+) 编码(\d+)",q))
                val=values[q.splitlines()[-1].split("站点")[1][:3]]
                if r["task"]=="classify":
                    val="甲" if int(val)>=int(re.search(r"等于(\d+)",q)[1]) else "乙"
                self.assertEqual(val,r["expected"])

    def test_official_import_format(self):
        raw = self.work / "fixture.jsonl"
        raw.write_text(json.dumps({"question":"What is 1200+30?", "answer":"method\n#### 1,230"}))
        dst = self.work / "extended.jsonl"
        subprocess.run([sys.executable,str(ROOT/"import_gsm8k.py"),"--count","1",
                        "--file",str(raw),"--out",str(dst)],check=True,capture_output=True)
        rows = load_items(dst)
        self.assertEqual(len(rows),49)
        self.assertEqual(rows[-1]["expected"],"1230")
