"""Build the optional CPU extension next to this file with Cython and setuptools."""
import os
from pathlib import Path
from setuptools import Extension, setup
from Cython.Build import cythonize

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    ext = Extension("_merge", ["_merge.pyx"], language="c++",
                    extra_compile_args=["/O2"] if os.name == "nt" else ["-O3"])
    setup(name="superbpe-merge", version="1.0",
          ext_modules=cythonize([ext], language_level=3, build_dir="build"),
          script_args=["build_ext", "--inplace"])
