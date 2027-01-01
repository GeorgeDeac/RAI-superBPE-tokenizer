"""Build the optional CPU extension next to this file with Cython and setuptools."""
import os
import sys
from pathlib import Path
from setuptools import Extension, setup
from Cython.Build import cythonize

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    flags = ["/O2"] if os.name == "nt" else ["-O3"]
    link = []
    if os.environ.get("RAI_SUPERBPE_OPENMP", "1") != "0":
        if os.name == "nt":
            flags.append("/openmp")
        elif sys.platform.startswith("linux"):
            flags.append("-fopenmp")
            link.append("-fopenmp")
    ext = Extension("_merge", ["_merge.pyx"], language="c++",
                    extra_compile_args=flags, extra_link_args=link)
    setup(name="superbpe-merge", version="1.0",
          ext_modules=cythonize([ext], language_level=3, build_dir="build"),
          script_args=["build_ext", "--inplace", "--force"])
