import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grokwatch.provenance import configure_torch  # noqa: E402

configure_torch(deterministic=True)   # the same settings as `cli run`
