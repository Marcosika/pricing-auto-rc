"""Configuration pytest : rend importables les modules de la racine (eda_rc, prep_rc) et ceux de analyses/."""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
for dossier in (RACINE, RACINE / "analyses"):
    if str(dossier) not in sys.path:
        sys.path.insert(0, str(dossier))
