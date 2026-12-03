"""Configuration pytest : rend les modules du dépôt (eda_rc, prep_rc) importables depuis tests/."""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))
