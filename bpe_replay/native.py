"""Build and import the byte-level BPE backend on first use."""

import os
import shlex
import subprocess
import sys
import sysconfig
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


@lru_cache(maxsize=1)
def engine_type():
    """Cache the extension by source, interpreter ABI, and pybind11 version."""
    import pybind11

    source = Path(__file__).with_name("engine.cpp")
    key = sha256(source.read_bytes() + pybind11.__version__.encode()).hexdigest()[:16]
    directory = source.parent / "__pycache__" / key
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / ("_engine" + sysconfig.get_config_var("EXT_SUFFIX"))
    if not library.is_file():
        temp = library.with_suffix(f".{os.getpid()}.tmp")
        cmd = shlex.split(os.environ.get("CXX", "c++"))
        cmd += ["-O3", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden"]
        if sys.platform == "darwin":
            cmd += ["-undefined", "dynamic_lookup"]
        cmd += [
            "-I" + sysconfig.get_path("include"),
            "-I" + pybind11.get_include(),
            str(source),
            "-o",
            str(temp),
        ]
        try:
            subprocess.run(cmd, check=True)
            temp.replace(library)
        finally:
            temp.unlink(missing_ok=True)
    spec = spec_from_file_location("_engine", library)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Engine
