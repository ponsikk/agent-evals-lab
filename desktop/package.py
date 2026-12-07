"""Build a portable Windows x64 bundle from the desktop-build uv group."""

import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
dist = root / "dist"
build = root / "build" / "desktop"
build.mkdir(parents=True, exist_ok=True)
subprocess.run(
    [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onefile",
        "--windowed",
        "--name",
        "AgentEvalsLab",
        "--distpath",
        str(dist),
        "--workpath",
        str(build),
        "--specpath",
        str(build),
        str(root / "desktop" / "windows.py"),
    ],
    cwd=root,
    check=True,
)
files = [
    root / n
    for n in (
        "compose.yaml",
        "Dockerfile",
        ".dockerignore",
        "pyproject.toml",
        "uv.lock",
        ".env.example",
        "README.md",
        "VACANCIES.md",
        "PROJECT_CONTEXT.md",
    )
]
for folder in ("lab", "tests"):
    files.extend(
        p
        for p in (root / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
with ZipFile(dist / "AgentEvalsLab-Windows-x64.zip", "w", ZIP_DEFLATED) as bundle:
    bundle.write(dist / "AgentEvalsLab.exe", "AgentEvalsLab.exe")
    for path in files:
        bundle.write(path, path.relative_to(root))
