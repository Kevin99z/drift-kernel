#!/usr/bin/env python3
"""Build the extension for this interpreter; requires pybind11 in its environment."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig


def main():
    try:
        import pybind11
    except ImportError:
        raise SystemExit(f"Install pybind11 with {sys.executable} -m pip install pybind11")
    root = Path(__file__).resolve().parents[1]
    sources = [root / name for name in ("src/kernel.cpp", "src/dynamics.cpp", "src/boost.cpp",
                                       "src/contact.cpp", "bindings/python/module.cpp")]
    output = root / "build" / "python" / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    output.parent.mkdir(parents=True, exist_ok=True)
    apple_compiler = Path("/Library/Developer/CommandLineTools/usr/bin/clang++")
    compiler = shlex.split(os.environ.get("CXX", str(apple_compiler) if
                                        sys.platform == "darwin" and apple_compiler.is_file() else "c++"))
    dependencies = sources + [root / "include/driftkernel/kernel.hpp", *(root / "include/driftkernel/core").glob("*.hpp"), Path(__file__)]
    if not output.exists() or any(path.stat().st_mtime > output.stat().st_mtime for path in dependencies):
        command = compiler + ["-std=c++17", "-O2", "-fPIC", "-fno-fast-math", "-Wall", "-Wextra", "-pedantic", "-shared"]
        if sys.platform == "darwin":
            command += ["-undefined", "dynamic_lookup"]
        command += ["-I", str(root / "include"), "-I", pybind11.get_include(),
                    "-I", sysconfig.get_path("include")]
        command += [str(path) for path in sources] + ["-o", str(output)]
        subprocess.run(command, check=True, cwd=root)
    print(output)


if __name__ == "__main__":
    main()
