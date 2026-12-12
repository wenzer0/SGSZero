"""Inline src/peixiu-core.mjs into src/tool-template.html and emit a single-file solver page at the project root."""
import re, pathlib

src = pathlib.Path(__file__).parent
out_dir = src.parent

core = (src / "peixiu-core.mjs").read_text(encoding="utf-8")
core = re.sub(r"^export\s+", "", core, flags=re.M)

tpl = (src / "tool-template.html").read_text(encoding="utf-8")
out = tpl.replace("//__PEIXIU_CORE__", core)
(out_dir / "裴秀-行图求解器.html").write_text(out, encoding="utf-8")
print("built:", len(out), "chars")
