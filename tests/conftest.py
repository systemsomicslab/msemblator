import sys
from pathlib import Path

# Test this checkout's code even when another copy of msemblator is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
