"""Write out/profiles.json: every association profile the UCL access list can produce."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import profiles  # noqa: E402

out = Path(__file__).resolve().parents[1] / "out" / "profiles.json"
P = profiles.uefa_profiles()
out.write_text(json.dumps(P))
print(len(P), "profiles ->", out)
