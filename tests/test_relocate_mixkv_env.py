"""Relocate MixKV venv pointers off a fake work volume."""

import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "relocate_mixkv_env.py"


def write(path: Path, text: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR)


class RelocateMixKVEnvTest(unittest.TestCase):
    def test_rewrites_venv_and_editable_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            old_venv = base / "work" / "mixkv-env"
            old_vllm = base / "work" / "vllm"
            old_ascend = base / "work" / "vllm-ascend"
            new_venv = base / "conda" / "envs" / "mixkv-env"

            write(old_venv / "pyvenv.cfg", f"home = {old_venv}\ninclude-system-site-packages = false\n")
            write(
                old_venv / "bin" / "vllm",
                f"#!{old_venv}/bin/python\nprint('ok')\n",
                executable=True,
            )
            site = old_venv / "lib" / "python3.12" / "site-packages"
            write(site / "__editable__.vllm-0.35.0.pth", f"{old_vllm}\n")
            write(site / "__editable__.vllm_ascend-0.35.0rc1.pth", f"{old_ascend}\n")
            write(site / "vllm-0.35.0.dist-info" / "direct_url.json", f'{{"url": "file://{old_vllm}"}}\n')
            write(old_vllm / "vllm" / "__init__.py", "__version__ = '0.35.0'\n")
            write(old_ascend / "vllm_ascend" / "__init__.py", "C = True\n")

            proc = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    "--old-venv", str(old_venv),
                    "--new-venv", str(new_venv),
                    "--old-vllm", str(old_vllm),
                    "--old-ascend", str(old_ascend),
                    "--python-home", str(base / "conda"),
                    "--skip-import-check",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((new_venv / "src" / "vllm" / "vllm" / "__init__.py").is_file())
            self.assertTrue((new_venv / "src" / "vllm-ascend" / "vllm_ascend" / "__init__.py").is_file())
            pth = (new_venv / "lib" / "python3.12" / "site-packages" / "__editable__.vllm-0.35.0.pth").read_text()
            self.assertIn(str(new_venv / "src" / "vllm"), pth)
            self.assertNotIn(str(old_vllm), pth)
            shebang = (new_venv / "bin" / "vllm").read_text().splitlines()[0]
            self.assertEqual(shebang, f"#!{new_venv}/bin/python")
            self.assertIn(f"home = {base / 'conda'}", (new_venv / "pyvenv.cfg").read_text())
            direct = (new_venv / "lib" / "python3.12" / "site-packages" / "vllm-0.35.0.dist-info" / "direct_url.json").read_text()
            self.assertIn(str(new_venv / "src" / "vllm"), direct)
            self.assertNotIn(str(old_venv), pth + direct)

    def test_dry_run_does_not_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            old_venv = base / "work" / "mixkv-env"
            new_venv = base / "conda" / "envs" / "mixkv-env"
            write(old_venv / "pyvenv.cfg", "home = /usr\n")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--old-venv", str(old_venv), "--new-venv", str(new_venv), "--dry-run"],
                check=True, capture_output=True, text=True,
            )
            self.assertFalse(new_venv.exists())
            self.assertIn("dry_run", proc.stdout)


if __name__ == "__main__":
    unittest.main()
