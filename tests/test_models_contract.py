"""Static check (no torch needed): every `from .<module> import <name>` in src/models/ must point to
a name that exists in that module. Catches errors like x3d.py importing `load_pytorchvideo` from i3d.py after i3d.py is replaced."""
import ast
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _top_level_names(tree):
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            names |= {t.id for t in targets if isinstance(t, ast.Name)}
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return names


def check_relative_imports(pkg_dir):
    """Return the list of 'file: from .mod import name' errors that cannot be resolved."""
    pkg_dir = Path(pkg_dir)
    problems = []
    for f in sorted(pkg_dir.glob("*.py")):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                target = pkg_dir / f"{node.module}.py"
                if not target.exists():
                    problems.append(f"{f.name}: missing module {node.module}.py")
                    continue
                have = _top_level_names(ast.parse(target.read_text(encoding="utf-8")))
                problems += [f"{f.name}: from .{node.module} import {a.name} (not found in {target.name})"
                             for a in node.names if a.name != "*" and a.name not in have]
    return problems


def test_detects_missing_name_and_module():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "i3d.py").write_text("def build_i3d():\n    pass\n")
        (d / "x3d.py").write_text("from .i3d import load_pytorchvideo, build_i3d\nfrom .nope import y\n")
        probs = check_relative_imports(d)
        assert any("load_pytorchvideo" in p for p in probs) and any("nope.py" in p for p in probs)
        assert not any("build_i3d" in p for p in probs)


def test_real_models_package_has_consistent_relative_imports():
    pkg = ROOT / "src" / "models"
    if pkg.exists():
        assert check_relative_imports(pkg) == []


def test_i3d_exposes_helpers_used_by_other_models():
    names = _top_level_names(ast.parse((ROOT / "src" / "models" / "i3d.py").read_text(encoding="utf-8")))
    assert {"load_pytorchvideo", "build_i3d", "I3DBackbone"} <= names
