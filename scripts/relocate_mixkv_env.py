#!/usr/bin/env python3
"""Move a MixKV venv off the work volume so WebStudio image save can keep it.

WebStudio snapshots the container rootfs. The work volume is a mount and is
not in the saved image. Conda ``envs/`` is on the rootfs.

Do not ``pip install -e``. Do not install this stack into ``feilian910``.
Copy the already-built venv and editable sources, then rewrite pointers.
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import sys
from pathlib import Path


SKIP_SUFFIXES = {
    ".so", ".so.1", ".a", ".o", ".pyc", ".pyo", ".whl",
    ".bin", ".pt", ".safetensors", ".onnx", ".tar", ".gz", ".zip",
}
TEXT_NAMES = {
    "pyvenv.cfg", "direct_url.json", "RECORD", "INSTALLER", "WHEEL",
    "METADATA", "top_level.txt", "entry_points.txt",
}


def is_probably_text(path: Path) -> bool:
    if path.name in TEXT_NAMES or path.suffix in {".pth", ".cfg", ".txt", ".json", ".py", ".sh", ".md"}:
        return True
    if path.suffix in SKIP_SUFFIXES:
        return False
    try:
        data = path.read_bytes()[:8000]
    except OSError:
        return False
    if b"\0" in data:
        return False
    return True


def rewrite_tree(root: Path, replacements: list[tuple[str, str]]) -> list[str]:
    updated = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        if not is_probably_text(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="surrogateescape")
        except OSError:
            continue
        new = text
        for old, dest in replacements:
            if old:
                new = new.replace(old, dest)
        if new != text:
            path.write_text(new, encoding="utf-8", errors="surrogateescape")
            updated.append(str(path.relative_to(root)))
    return updated


def remaining_hits(root: Path, needles: list[str]) -> list[str]:
    hits = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink() or not is_probably_text(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="surrogateescape")
        except OSError:
            continue
        if any(needle and needle in text for needle in needles):
            hits.append(str(path.relative_to(root)))
    return hits


def copy_replace(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest, symlinks=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-venv", type=Path, required=True, help="MixKV venv currently on the work volume")
    parser.add_argument("--new-venv", type=Path, required=True, help="Destination on the image rootfs, usually conda envs/mixkv-env")
    parser.add_argument("--old-vllm", type=Path, help="Editable vLLM source on the work volume")
    parser.add_argument("--old-ascend", type=Path, help="Editable vLLM-Ascend source on the work volume")
    parser.add_argument("--old-ops", type=Path, help="Optional extra ACLNN vendor dir on the work volume")
    parser.add_argument("--python-home", type=Path, help="Rewrite pyvenv.cfg home= to this interpreter prefix")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-import-check", action="store_true", help="Skip launching the new venv Python")
    return parser.parse_args(argv)


def plan(args: argparse.Namespace) -> dict:
    old_venv = args.old_venv.resolve()
    new_venv = args.new_venv.resolve()
    src_root = new_venv / "src"
    mapping = {
        "old_venv": str(old_venv),
        "new_venv": str(new_venv),
        "old_vllm": str(args.old_vllm.resolve()) if args.old_vllm else None,
        "new_vllm": str(src_root / "vllm") if args.old_vllm else None,
        "old_ascend": str(args.old_ascend.resolve()) if args.old_ascend else None,
        "new_ascend": str(src_root / "vllm-ascend") if args.old_ascend else None,
        "old_ops": str(args.old_ops.resolve()) if args.old_ops else None,
        "new_ops": str(src_root / "cann-ops-custom") if args.old_ops else None,
        "python_home": str(args.python_home.resolve()) if args.python_home else None,
    }
    if str(old_venv) in str(new_venv) or str(new_venv).startswith(str(old_venv) + os.sep):
        raise SystemExit("new-venv must not sit inside old-venv")
    return mapping


def apply(mapping: dict, *, dry_run: bool) -> dict:
    old_venv = Path(mapping["old_venv"])
    new_venv = Path(mapping["new_venv"])
    if not old_venv.is_dir():
        raise SystemExit(f"old-venv not found: {old_venv}")
    if dry_run:
        return {"dry_run": True, "mapping": mapping}

    copy_replace(old_venv, new_venv)
    if mapping["old_vllm"]:
        copy_replace(Path(mapping["old_vllm"]), Path(mapping["new_vllm"]))
    if mapping["old_ascend"]:
        copy_replace(Path(mapping["old_ascend"]), Path(mapping["new_ascend"]))
    if mapping["old_ops"]:
        copy_replace(Path(mapping["old_ops"]), Path(mapping["new_ops"]))

    replacements = [
        (mapping["old_venv"], mapping["new_venv"]),
        (mapping["old_vllm"], mapping["new_vllm"]),
        (mapping["old_ascend"], mapping["new_ascend"]),
        (mapping["old_ops"], mapping["new_ops"]),
    ]
    replacements = [(old, new) for old, new in replacements if old and new]
    # Longer prefixes first so nested work-volume paths rewrite once.
    replacements.sort(key=lambda item: len(item[0]), reverse=True)
    updated = rewrite_tree(new_venv, replacements)

    pyvenv = new_venv / "pyvenv.cfg"
    if mapping["python_home"] and pyvenv.is_file():
        lines = []
        for line in pyvenv.read_text(encoding="utf-8").splitlines():
            if line.startswith("home =") or line.startswith("home="):
                lines.append(f"home = {mapping['python_home']}")
            else:
                lines.append(line)
        pyvenv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    python_bin = new_venv / "bin" / "python"
    if python_bin.exists():
        python_bin.chmod(python_bin.stat().st_mode | stat.S_IXUSR)

    needles = [old for old, _ in replacements]
    leftover = remaining_hits(new_venv, needles)
    return {
        "new_venv": str(new_venv),
        "updated_files": updated,
        "leftover_work_paths": leftover,
    }


def verify_imports(new_venv: Path) -> dict:
    python = new_venv / "bin" / "python"
    if not python.exists():
        return {"ok": False, "error": "new venv has no bin/python"}
    code = (
        "import pathlib, vllm, vllm_ascend, os\n"
        "venv = pathlib.Path(os.environ['MIXKV_NEW_VENV']).resolve()\n"
        "files = [pathlib.Path(vllm.__file__).resolve(), pathlib.Path(vllm_ascend.__file__).resolve()]\n"
        "print(vllm.__version__)\n"
        "print(files[0])\n"
        "print(files[1])\n"
        "bad = [str(p) for p in files if venv not in p.parents and p != venv]\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    env = os.environ.copy()
    env["MIXKV_NEW_VENV"] = str(new_venv)
    import subprocess
    proc = subprocess.run([str(python), "-E", "-c", code], env=env, capture_output=True, text=True)
    return {
        "ok": proc.returncode == 0,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mapping = plan(args)
    result = apply(mapping, dry_run=args.dry_run)
    leftover = result.get("leftover_work_paths") or []
    print(result if args.dry_run else {
        "new_venv": result["new_venv"],
        "updated": len(result["updated_files"]),
        "leftover_work_paths": leftover,
    })
    if leftover:
        print("rewrite left work-volume paths in:", file=sys.stderr)
        for item in leftover:
            print(" ", item, file=sys.stderr)
        return 1
    if args.dry_run or args.skip_import_check:
        return 0
    check = verify_imports(Path(mapping["new_venv"]))
    print({"import_check": check["ok"], "detail": check.get("stdout") or check.get("stderr")})
    if not check["ok"]:
        print(
            "import still fails or still points outside the new venv; "
            "fix pointers, do not pip install -e",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
