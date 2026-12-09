"""Tests never start a model download, and never read or write the store of the person who runs them."""

import os
import tempfile

os.environ["KANERVA_EMBEDDER"] = "off"
os.environ["KANERVA_HOME"] = tempfile.mkdtemp(prefix="kanerva-tests-")
os.environ.pop("CLAUDE_CODE_ENTRYPOINT", None)
os.environ.pop("KANERVA_GATE_SHIFT", None)
