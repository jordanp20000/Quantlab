"""Import every module under ``src`` to catch import-time errors and warnings."""
import importlib
import pkgutil
import sys

sys.path.insert(0, "src")

import src

ok, errors = [], []
for m in pkgutil.walk_packages(src.__path__, prefix="src."):
    try:
        importlib.import_module(m.name)
        ok.append(m.name)
    except Exception as exc:
        errors.append((m.name, repr(exc)))

print(f"imported {len(ok)} modules OK")
for name, err in errors:
    print("FAIL:", name, "->", err)
print("IMPORT-CHECK-DONE")

