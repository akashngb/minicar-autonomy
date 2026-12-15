"""Make ``minicar_core`` importable when running scripts from a checkout."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.join(ROOT, "src", "minicar_core")
if CORE not in sys.path:
    sys.path.insert(0, CORE)
RESULTS = os.path.join(ROOT, "results")
