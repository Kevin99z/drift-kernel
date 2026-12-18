#!/usr/bin/env python3
"""Build the extensions for this interpreter; requires pybind11 in its environment.

_web50: full-track RaceBatch at 50 Hz (historical extension name).
_native: persistent simulation (double). _batch: batched corner environment in double (Python-env parity).
_batch_f32: the same environment in float, without FMA contraction, as the CPU reference for the CUDA build.
"""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tempfile

KERNEL = ("src/kernel.cpp", "src/dynamics.cpp", "src/boost.cpp", "src/contact.cpp")
TARGETS = {
    "_native": (("bindings/python/module.cpp", "src/race.cpp"), []),
    "_web50": (("bindings/python/race_module.cpp","src/race.cpp","src/race_batch.cpp"), ["-ffp-contract=off","-fvisibility=hidden","-fvisibility-inlines-hidden"]),
    "_batch": (("bindings/python/batch_module.cpp",), []),
    "_batch_f32": (("bindings/python/batch_module.cpp",), ["-DDK_BATCH_REAL=float", "-DDK_BATCH_MODULE=_batch_f32", "-ffp-contract=off"]),
}


def main():
    try:
        import pybind11
    except ImportError:
        raise SystemExit(f"Install pybind11 with {sys.executable} -m pip install pybind11")
    root = Path(__file__).resolve().parents[1]
    apple_compiler = Path("/Library/Developer/CommandLineTools/usr/bin/clang++")
    compiler = shlex.split(os.environ.get("CXX", str(apple_compiler) if
                                        sys.platform == "darwin" and apple_compiler.is_file() else "c++"))
    headers = [root / "include/driftkernel/kernel.hpp", *(root / "include/driftkernel").glob("*/*.hpp"),
               *(root / "bindings").rglob("*.hpp"), *(root / "include/driftkernel").glob("race*.hpp"),
               root / "src/race_space.inc", Path(__file__)]
    selected = sys.argv[1:] or list(TARGETS)
    for name in selected:
        extra_sources, flags = TARGETS[name]
        sources = [root / s for s in KERNEL + extra_sources]
        output = root / "build" / "python" / (name + sysconfig.get_config_var("EXT_SUFFIX"))
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists() and all(path.stat().st_mtime <= output.stat().st_mtime for path in sources + headers):
            print(output); continue
        command = compiler + ["-std=c++17", "-O2", "-fPIC", "-fno-fast-math", "-Wall", "-Wextra", "-pedantic", "-shared", *flags]
        if sys.platform == "darwin":
            command += ["-undefined", "dynamic_lookup"]
        command += ["-I", str(root / "include"), "-I", pybind11.get_include(), "-I", sysconfig.get_path("include")]
        # The frozen solver must retain the original _batch rounding, while
        # race.cpp must use the same precision as Node and the race batch.
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            race = root / "src/race.cpp"
            if name == "_native":
                obj = Path(temp) / "race.o"
                compile_args = command[:command.index("-shared")]
                subprocess.run(compile_args + ["-I", str(root / "include"), "-ffp-contract=off",
                                               "-c", str(race), "-o", str(obj)], check=True, cwd=root)
                sources[sources.index(race)] = obj
            candidate = Path(temp) / output.name
            subprocess.run(command + [str(path) for path in sources] + ["-o", str(candidate)], check=True, cwd=root)
            candidate.replace(output)
        print(output)


if __name__ == "__main__":
    main()
