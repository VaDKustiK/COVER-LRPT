from importlib.metadata import distribution
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
# Editable installs use the checkout. Wheels carry their data inside the installed package.
CHECKOUT = MODULE_DIR.parent if MODULE_DIR.name == "src" else None
DATA_ROOT = CHECKOUT or MODULE_DIR


def public_file(name: str) -> Path:
    """Find a root-level resource in a checkout or in the installed distribution."""
    if CHECKOUT:
        return CHECKOUT / name
    for entry in distribution("cover-lrpt").files or ():
        if entry.parts[-3:] == ("share", "cover-lrpt", name):
            return Path(entry.locate())
    raise FileNotFoundError(f"missing COVER-LRPT resource: {name}")
