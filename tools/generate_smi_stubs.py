"""AMD SMI's Python wrapper looks up every symbol at import, even unused ones."""

import re
import sys
from pathlib import Path

header, source, output = map(Path, sys.argv[1:])
declarations = re.sub(r"/\*.*?\*/|//[^\n]*", "", header.read_text(), flags=re.S)
signatures = re.findall(r"amdsmi_status_t\s+(amdsmi_\w+)\s*(\([^;]*?\))\s*;", declarations)
implemented = set(re.findall(r"amdsmi_status_t\s+(amdsmi_\w+)\s*\(", source.read_text()))
if not implemented or not implemented.issubset(dict(signatures)):
    raise SystemExit("AMD SMI implementation and header disagree")

with output.open("w") as out:
    # Python binds CPU API declarations too, even for a GPU-only process.
    out.write("#define ENABLE_ESMI_LIB\n#include <amd_smi/amdsmi.h>\n")
    for name, args in signatures:
        if name not in implemented:
            out.write(f"amdsmi_status_t {name}{args} {{ return AMDSMI_STATUS_NOT_SUPPORTED; }}\n")
