"""Check the shipped DSOs without loading a GPU runtime. Optionally compare ROCm's ELF."""
import re
import subprocess
import sys
from pathlib import Path


def readelf(path, option):
    return subprocess.check_output(["readelf", "--wide", option, str(path)], universal_newlines=True)


def hip_exports(path):
    symbols = readelf(path, "--dyn-syms")
    if re.search(r"\bcu[A-Z]\w*(?:@|$)", symbols, re.M):
        raise SystemExit("Visible CUDA driver symbol in " + str(path))
    return set(re.findall(r"\b((?:__)?hip\w+@@hip_\d+\.\d+)", symbols))


hip, smi, clock = map(Path, sys.argv[1:4])
for path, name in [(hip, "libamdhip64.so.7"), (smi, "libamd_smi.so.26"), (clock, "libfc_xclock.so")]:
    dynamic = readelf(path, "--dynamic")
    if not re.search(r"SONAME.*\[" + re.escape(name) + r"\]", dynamic):
        raise SystemExit("Unexpected SONAME in " + str(path))
    for library in re.findall(r"NEEDED.*?\[([^]]+)\]", dynamic):
        if library.startswith(("libcuda", "libamdhip", "libhsa", "libnvidia", "libmpi_gtl_cuda")):
            raise SystemExit(f"{path} depends on {library}. Configure with plain GCC or Clang.")

manifest = (Path(__file__).resolve().parents[1] / "src/hip.map").read_text()
expected = {name + "@@" + version
            for version, group in re.findall(r"(hip_\d+\.\d+)\s*\{([^}]+)\}", manifest)
            for name in re.findall(r"((?:__)?hip\w+);", group)}
actual = hip_exports(hip)
if not actual or actual != expected:
    raise SystemExit(f"HIP export mismatch: {actual ^ expected}")
if len(sys.argv) == 5:
    reference = set(readelf(sys.argv[4], "--dyn-syms").split())
    missing = [symbol for symbol in actual if symbol not in reference]
    if missing:
        raise SystemExit(f"Missing from reference HIP runtime: {missing}")
print(f"Verified {len(actual)} versioned HIP symbols and dependencies of all three libraries")
