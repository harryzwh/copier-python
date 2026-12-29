#!/usr/bin/env python3
"""Post-generation tasks for the copier template."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def fail(message: str) -> None:
    print(f"错误: {message}", file=sys.stderr)
    raise SystemExit(1)


def query_python_version(executable: str) -> str | None:
    try:
        result = subprocess.run(
            [
                executable,
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode == 0:
        version = result.stdout.strip()
        if re.fullmatch(r"\d+\.\d+", version):
            return version
    return None


def query_python_version_from_output(executable: str) -> str | None:
    try:
        result = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode == 0:
        match = re.search(r"Python\s+(\d+\.\d+)", result.stdout)
        if match:
            return match.group(1)
    return None


def detect_python_version() -> str:
    uv = shutil.which("uv")
    if uv:
        try:
            result = subprocess.run(
                [uv, "python", "find"],
                capture_output=True,
                text=True,
                check=False,
                cwd=os.path.expanduser("~"),
            )
        except OSError:
            result = None
        if result is not None and result.returncode == 0:
            python_path = result.stdout.strip().splitlines()
            if python_path:
                version = query_python_version(python_path[-1].strip())
                if version is None:
                    version = query_python_version_from_output(python_path[-1].strip())
                if version:
                    return version

    for executable_name in ("python3", "python"):
        executable = shutil.which(executable_name)
        if not executable:
            continue
        version = query_python_version(executable)
        if version is None:
            version = query_python_version_from_output(executable)
        if version:
            return version

    fail(
        "无法检测 Python 版本：uv python find 失败，且未找到可用的 python3/python；"
        "请安装 uv 或 Python 后重试。"
    )
    raise AssertionError("unreachable")


def run_capture(command: list[str]) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None


def has_nvidia_gpu() -> bool:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    for query in (
        [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
        [nvidia_smi, "-L"],
    ):
        result = run_capture(query)
        if result is not None and result.returncode == 0 and result.stdout.strip():
            return True
    return False


def parse_cuda_output(text: str) -> str | None:
    match = re.search(r"CUDA(?:\s+UMD)?\s+Version\s*:\s*(\d+(?:\.\d+)?)", text)
    if match:
        return match.group(1)
    match = re.search(r"release\s+(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def parse_cuda_version_env(value: str) -> str | None:
    match = re.fullmatch(r"\s*(\d+)\.(\d+)(?:\.\d+)?\s*", value)
    if match:
        return f"cu{match.group(1)}{match.group(2)}"
    return None


def detect_cuda_tag() -> str | None:
    if not has_nvidia_gpu():
        print("未检测到 NVIDIA 显卡，跳过 PyTorch CUDA 索引配置。")
        return None

    cuda_version = os.environ.get("CUDA_VERSION", "")
    if cuda_version.strip():
        tag = parse_cuda_version_env(cuda_version)
        if tag:
            return tag
        print(
            f"警告: 无法解析环境变量 CUDA_VERSION={cuda_version!r}，尝试自动检测本地 CUDA 版本。",
            file=sys.stderr,
        )

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        for query in ([nvidia_smi, "-q"], [nvidia_smi]):
            result = run_capture(query)
            if result is not None and result.returncode == 0:
                version = parse_cuda_output(result.stdout)
                if version:
                    return "cu" + version.replace(".", "")

    nvcc = shutil.which("nvcc")
    if nvcc:
        result = run_capture([nvcc, "--version"])
        if result is not None and result.returncode == 0:
            version = parse_cuda_output(result.stdout)
            if version:
                return "cu" + version.replace(".", "")

    print(
        "警告: 检测到 NVIDIA 显卡，但无法确定本地 CUDA 版本，"
        "已省略 PyTorch CUDA 索引配置。",
        file=sys.stderr,
    )
    return None


def update_pytorch_index(text: str) -> str:
    start_marker = "# __PYTORCH_INDEX_START__"
    end_marker = "# __PYTORCH_INDEX_END__"
    pattern = re.compile(
        rf"{re.escape(start_marker)}\n(.*?){re.escape(end_marker)}\n(?:\n)?",
        re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        fail("pyproject.toml 中缺少 PyTorch 索引占位块，模板可能已损坏。")
    block_body = match.group(1)
    cuda_tag = detect_cuda_tag()
    if cuda_tag:
        if "__CUDA_TAG__" not in block_body:
            fail("pyproject.toml 的 PyTorch 索引占位块缺少 __CUDA_TAG__。")
        print(f"检测到 NVIDIA 显卡，使用 PyTorch CUDA 索引: {cuda_tag}", flush=True)
        replacement = block_body.replace("__CUDA_TAG__", cuda_tag) + "\n"
    else:
        replacement = ""
    return text[: match.start()] + replacement + text[match.end() :]


def git_config_value(key: str) -> str:
    try:
        result = subprocess.run(
            ["git", "config", "--get", key],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def toml_escape(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)[1:-1]


def patch_project_files(author_name_arg: str, author_email_arg: str) -> None:
    project_dir = Path.cwd()

    pyproject_path = project_dir / "pyproject.toml"
    if not pyproject_path.exists():
        fail(f"未找到 {pyproject_path}，无法写入项目元数据。")
    text = pyproject_path.read_text(encoding="utf-8")

    for placeholder in ("__PYTHON_VERSION__", "__AUTHOR_NAME__", "__AUTHOR_EMAIL__"):
        if placeholder not in text:
            fail(f"pyproject.toml 中缺少占位符 {placeholder}，模板可能已损坏。")

    python_version = detect_python_version()

    author_name = author_name_arg.strip() or git_config_value("user.name")
    if not author_name:
        fail(
            "无法获取作者姓名：git config user.name 未配置。"
            "请先执行 `git config --global user.name \"Your Name\"`，"
            "或通过 `--data author_name=...` 重新运行 copier。"
        )

    author_email = author_email_arg.strip() or git_config_value("user.email")
    if not author_email:
        fail(
            "无法获取作者邮箱：git config user.email 未配置。"
            "请先执行 `git config --global user.email \"you@example.com\"`，"
            "或通过 `--data author_email=...` 重新运行 copier。"
        )

    replacements = {
        "__PYTHON_VERSION__": python_version,
        "__AUTHOR_NAME__": toml_escape(author_name),
        "__AUTHOR_EMAIL__": toml_escape(author_email),
    }
    for placeholder, value in replacements.items():
        text = text.replace(placeholder, value)
    text = update_pytorch_index(text)
    pyproject_path.write_text(text, encoding="utf-8")

    (project_dir / ".python-version").write_text(f"{python_version}\n", encoding="utf-8")


def init_git_repository() -> None:
    project_dir = Path.cwd()
    if (project_dir / ".git").exists():
        print("目标目录已存在 .git，跳过 git init。")
        return
    try:
        result = subprocess.run(["git", "init"], check=False)
    except OSError as exc:
        fail(f"无法执行 git init：{exc}")
        return
    if result.returncode != 0:
        fail("git init 执行失败。")


def split_extra_skills(raw: str) -> list[str]:
    packages: list[str] = []
    for item in re.split(r"[,，]", raw):
        package = item.strip()
        if package:
            packages.append(package)
    return packages


def install_skills(selected_json: str, extra_raw: str) -> None:
    try:
        selected = json.loads(selected_json)
    except json.JSONDecodeError:
        selected = []
    packages: list[str] = []
    if isinstance(selected, list):
        for item in selected:
            package = str(item).strip()
            if package and package not in packages:
                packages.append(package)
    for package in split_extra_skills(extra_raw):
        if package not in packages:
            packages.append(package)

    if not packages:
        print("未选择任何 skills 包，跳过安装。")
        return

    npx = shutil.which("npx")
    if not npx:
        print(
            "警告: 未找到 npx，跳过 skills 安装；如需安装请先安装 Node.js。",
            file=sys.stderr,
        )
        return

    for package in packages:
        print(f"正在安装 skills 包: {package}", flush=True)
        command = [
            npx,
            "-y",
            "skills@latest",
            "add",
            package,
            "-y",
            "-p",
            "--no-telemetry",
        ]
        try:
            result = subprocess.run(command, check=False)
        except OSError as exc:
            print(
                f"警告: 安装 skills 包 {package} 失败: {exc}",
                file=sys.stderr,
            )
            continue
        if result.returncode != 0:
            print(
                f"警告: 安装 skills 包 {package} 失败（退出码 {result.returncode}），继续生成项目。",
                file=sys.stderr,
            )


def main() -> None:
    if len(sys.argv) < 2:
        fail("缺少子命令。")
    command = sys.argv[1]
    if command == "project":
        author_name = sys.argv[2] if len(sys.argv) > 2 else ""
        author_email = sys.argv[3] if len(sys.argv) > 3 else ""
        patch_project_files(author_name, author_email)
    elif command == "git":
        init_git_repository()
    elif command == "skills":
        selected_json = sys.argv[2] if len(sys.argv) > 2 else "[]"
        extra_raw = sys.argv[3] if len(sys.argv) > 3 else ""
        install_skills(selected_json, extra_raw)
    else:
        fail(f"未知子命令: {command}")


if __name__ == "__main__":
    main()
