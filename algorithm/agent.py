"""初始化 JiuwenSwarm，并把单次 Agent 调用的输出转为评测结果。"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


PACKAGE = "workswarm==0.2.10"
PRECISION_PACKAGE = "workswarm==0.2.10+mixprecision.1"
CLI_NAMES = ("jiuwenswarm-init", "jiuwenswarm-process")


class AgentFailure(ValueError):
    def __init__(self, message, *, status):
        super().__init__(message)
        self.status = status


def command_env(command):
    bin_dir = str(Path(command).parent)
    return dict(os.environ, PATH=os.pathsep.join((bin_dir, os.environ.get("PATH", os.defpath))))


def prepare_wheelhouse(source, work_dir):
    if source.is_dir():
        return source
    if source.suffix.lower() != ".zip":
        raise ValueError(f"找不到 wheels 目录或 ZIP：{source}")

    with ZipFile(source) as archive:
        wheels = []
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if not member.is_dir() and path.parent == PurePosixPath("wheels") and path.suffix == ".whl":
                wheels.append((member, path.name))
        if not any(name.startswith("workswarm-") for _, name in wheels):
            raise ValueError(f"{source} 的 wheels/ 目录中缺少 WorkSwarm wheel")
        destination = work_dir / "wheels"
        destination.mkdir()
        # 只提取 wheels/ 的文件，并以文件名写入作业临时目录。
        for member, name in wheels:
            with archive.open(member) as stream, (destination / name).open("xb") as target:
                shutil.copyfileobj(stream, target)
    return destination


def install_workswarm(work_dir, wheelhouse):
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        raise ValueError("安装 WorkSwarm 需要 Python 3.11–3.13，或传入 --jiuwenswarm-bin-dir")
    options = []
    package = PACKAGE
    if os.environ.get("MIXKV_AGENT_PRECISION_POLICY"):
        if not wheelhouse:
            raise ValueError("精度占位策略需要预装的 MixPrecision WorkSwarm 或包含修改版 wheel 的离线目录")
        package = PRECISION_PACKAGE
    if wheelhouse:
        source = prepare_wheelhouse(Path(wheelhouse), work_dir)
        options = ["--no-index", "--find-links", str(source)]

    environment = work_dir / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(environment)],
                   check=True, timeout=180, stdout=sys.stderr)
    bin_dir = environment / "bin"
    pip = [str(bin_dir / "python"), "-m", "pip", "--disable-pip-version-check", "--no-input"]
    subprocess.run([*pip, "install", *options, package], check=True, timeout=900, stdout=sys.stderr)
    return bin_dir


def setup(work_dir, bin_dir, wheelhouse):
    commands = [shutil.which(name) for name in CLI_NAMES] if not bin_dir else []
    if not bin_dir and (wheelhouse or not all(commands)):
        bin_dir = install_workswarm(work_dir, wheelhouse)
    if bin_dir:
        commands = [shutil.which(str(Path(bin_dir) / name)) for name in CLI_NAMES]
    if not all(commands):
        raise ValueError(f"{bin_dir} 中需要可执行的 jiuwenswarm-init 和 jiuwenswarm-process")
    init, cli = [os.path.abspath(command) for command in commands]
    subprocess.run([init], cwd=work_dir, env=command_env(init), stdin=subprocess.DEVNULL, stdout=sys.stderr,
                   check=True, timeout=180)
    return cli


def read_json_answer(document):
    if not isinstance(document, dict) or document.get("ok") is not True:
        raise ValueError("JiuwenSwarm JSON 未报告任务成功")
    final = ""
    deltas = []
    usage = {}
    for event in document["events"]:
        event_type = event["event_type"]
        payload = event.get("payload") or {}
        if event_type == "chat.tool_call":
            # 评分使用最后一次工具调用后的回答。
            deltas.clear()
            final = ""
            continue
        if event_type == "chat.usage_summary":
            usage = payload.get("usage") or {}
            continue
        if event_type not in {"chat.delta", "chat.final"}:
            continue
        content = next((payload[key] for key in ("delta", "content", "text", "message", "answer")
                        if isinstance(payload.get(key), str) and payload[key]), "")
        if event_type == "chat.delta":
            deltas.append(content)
        elif content:
            final = content
    streamed = "".join(deltas)
    if not final or final in streamed:
        answer = streamed
    elif final.startswith(streamed):
        answer = final
    else:
        answer = streamed + final
    return {
        "answer": answer.strip(),
        "agent_session_id": document.get("session_id"),
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
    }


class Agent:
    def __init__(self, log_path, *, runtime_dir=None):
        self.cli = os.environ.get("MIXKV_AGENT_CLI")
        if not self.cli:
            raise ValueError("JiuwenSwarm 初始化失败，查看 jiuwenswarm-init.log")
        self.timeout = int(os.environ.get("MIXKV_AGENT_TIMEOUT", "180"))
        self.env = command_env(self.cli)
        runtime_dir = runtime_dir or Path(os.environ["MIXKV_AGENT_DIR"])
        self.work_dir = runtime_dir / "tasks"
        self.work_dir.mkdir(exist_ok=True)
        self.log_path = log_path
        self.output_format = "json"
        self.precision_policy = os.environ.get("MIXKV_AGENT_PRECISION_POLICY")

    def initialize_runtime(self):
        runtime_dir = self.work_dir.parent
        data_dir = runtime_dir / ".jiuwenswarm"
        self.env.update(JIUWENSWARM_HOME=str(runtime_dir), JIUWENSWARM_DATA_DIR=str(data_dir),
                        JIUWENSWARM_CONFIG_DIR=str(data_dir / "config"), MIXKV_AGENT_DIR=str(runtime_dir))
        init = Path(self.cli).with_name(CLI_NAMES[0])
        with self.log_path.open("a", encoding="utf-8") as log:
            try:
                subprocess.run([str(init)], cwd=runtime_dir, env=self.env, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            except (OSError, subprocess.SubprocessError) as error:
                raise ValueError(f"JiuwenSwarm 基线工作区初始化失败，查看 {self.log_path}") from error

    def diagnostics(self, pid):
        directory = Path(self.env["JIUWENSWARM_DATA_DIR"]) / "infra/logs/process_cli"
        path = next(directory.glob(f"*-{pid}-*.log"), None)
        if path is None:
            return ""
        with suppress(OSError), path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 8192))
            return stream.read().decode("utf-8", errors="replace")
        return ""

    def invoke(self, flags, prompt, log, work_dir):
        output_flags = ["--output", "json"] if self.output_format == "json" else []
        command = [*flags, *output_flags, "--", prompt]
        start = time.perf_counter()
        with subprocess.Popen(command, cwd=work_dir, env=self.env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace", start_new_session=True) as process:
            try:
                stdout, stderr = process.communicate(timeout=self.timeout + 15)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                raise
        seconds = round(time.perf_counter() - start, 4)
        if process.returncode:
            stderr = (stderr + "\n" + self.diagnostics(process.pid)).rstrip()
        if stderr:
            print(stderr.rstrip(), file=log)
        return process.returncode, stdout, stderr, seconds

    def solve(self, item, api_base, model, *, work_dir=None):
        flags = [self.cli, "--model", model, "--api-base", api_base,
                 "--api-key-env", "VLLM_API_KEY", "--model-provider", "OpenAI",
                 "--timeout", str(self.timeout)]
        if self.precision_policy:
            flags.extend(("--kv-precision-policy", self.precision_policy))
        work_dir = work_dir or self.work_dir
        prompt = item["prompt"]
        with self.log_path.open("a", encoding="utf-8") as log:
            print(f"sample={item['id']} api_base={api_base} model={model}", file=log, flush=True)
            try:
                code, stdout, stderr, seconds = self.invoke(flags, prompt, log, work_dir)
                # WorkSwarm 0.2.8–0.2.10 在任务启动前拒绝非交互 JSON 输出。
                if (self.output_format == "json" and code == 2
                        and "非交互式命令不支持 --output" in stderr):
                    self.output_format = "text"
                    print("CLI 禁用了非交互 JSON 输出，改用文本输出。", file=log)
                    code, stdout, _, seconds = self.invoke(flags, prompt, log, work_dir)
                if code:
                    status = "timeout" if code == 124 else "agent_error"
                    raise AgentFailure(f"JiuwenSwarm 退出码 {code}", status=status)
                result = (read_json_answer(json.loads(stdout)) if self.output_format == "json"
                          else {"answer": stdout.strip()})
                if not result["answer"]:
                    raise ValueError("JiuwenSwarm 未返回答案")
            except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
                print(str(error), file=log)
                status = "timeout" if isinstance(error, subprocess.TimeoutExpired) else getattr(
                    error, "status", "agent_error"
                )
                raise AgentFailure(
                    f"样本 {item['id']} 的 Agent 执行失败，查看 {self.log_path}：{error}",
                    status=status,
                ) from error
        return dict(result, agent_output_format=self.output_format, seconds=seconds)


if __name__ == "__main__":
    try:
        directory, bin_dir, wheelhouse = sys.argv[1:]
        print(setup(Path(directory), bin_dir, wheelhouse))
    except (BadZipFile, OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"JiuwenSwarm 初始化失败：{error}") from error
