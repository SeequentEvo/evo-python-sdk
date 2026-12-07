from __future__ import annotations

import ast
import importlib
import inspect
import re
import subprocess
import sys
import textwrap
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple

import pytest

from evo.common.mcp import McpToolMetadata, get_mcp_tool_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = sorted((REPO_ROOT / "packages").glob("*/pyproject.toml"))

# A (module name, top-level name) pair. MCP applies the same resolution rules to installed wheel sources.
Name = tuple[str, str]


class SourceModule(NamedTuple):
    is_package: bool
    source: str
    location: str


class ParsedModule(NamedTuple):
    bindings: dict[str, Name | None]
    exports: list[str]
    dynamic_exports: bool


class Operation(NamedTuple):
    public_module: str
    module: str
    client: str
    method: str


def _declared_methods(source: str, location: str) -> set[tuple[str, str]]:
    if Path(location).as_posix() == "evo/common/mcp.py" or "mcp" not in source:
        return set()
    tree = ast.parse(source, filename=location)
    hint = "use the canonical import 'from evo.common.mcp import mcp_tool' and direct @mcp_tool(...) decorators"
    allowed_references: set[ast.AST] = set()
    canonical_import = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (alias.name == "evo.common.mcp" or alias.name.startswith("evo.common.mcp.")), (
                    f"{location}:{node.lineno}: {hint}"
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                diagnostic = f"{location}:{node.lineno}: {hint}"
                if alias.name == "mcp_tool" or alias.asname == "mcp_tool":
                    assert (
                        node in tree.body
                        and node.level == 0
                        and node.module == "evo.common.mcp"
                        and alias.name == "mcp_tool"
                        and alias.asname is None
                    ), diagnostic
                    canonical_import = True
                    allowed_references.add(alias)
                else:
                    assert not (
                        node.module == "evo.common.mcp"
                        and alias.name == "*"
                        or node.level
                        and (node.module or "").split(".")[-1] == "mcp"
                        or alias.name == "mcp"
                        and (node.level or node.module == "evo.common")
                    ), diagnostic

    owners = {
        method: cls.name
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for method in cls.body
        if isinstance(method, ast.AsyncFunctionDef)
    }
    declarations = set()
    for node in ast.walk(tree):
        for decorator in getattr(node, "decorator_list", []):
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if not (isinstance(target, ast.Name) and target.id == "mcp_tool"):
                continue
            diagnostic = f"{location}:{decorator.lineno}"
            assert canonical_import, f"{diagnostic}: {hint}"
            assert isinstance(decorator, ast.Call), f"{diagnostic}: mcp_tool requires explicit effect metadata"
            assert node in owners, f"{diagnostic}: mcp_tool must decorate an async method of a module-level class"
            method = (owners[node], node.name)
            assert method not in declarations, f"{diagnostic}: duplicate mcp_tool decorator"
            declarations.add(method)
            allowed_references.add(target)

    # Inspect identifiers, not string literals in docstrings or __all__ re-exports.
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword):
            continue
        uses_marker = any(
            field in {"id", "attr", "name", "asname", "arg", "rest"}
            and value == "mcp_tool"
            or field in {"names", "kwd_attrs"}
            and "mcp_tool" in value
            for field, value in ast.iter_fields(node)
        )
        assert not uses_marker or node in allowed_references, (
            f"{location}:{node.lineno}: unsupported mcp_tool reference; {hint}"
        )
    return declarations


def _source_modules(files: Mapping[Path, str]) -> dict[str, SourceModule]:
    modules = {}
    for path, source in files.items():
        parts = path.with_suffix("").parts
        is_package = parts[-1] == "__init__"
        modules[".".join(parts[:-1] if is_package else parts)] = SourceModule(is_package, source, str(path))
    return modules


def _module_bindings(name: str, module: SourceModule) -> ParsedModule:
    """Return top-level classes (None) and `from` imports, plus the module's literal `__all__`."""
    tree = ast.parse(module.source, filename=module.location)
    bindings: dict[str, Name | None] = {}
    seen: set[str] = set()

    def bind(name: str, target: Name | None) -> None:
        if name in seen:
            bindings.pop(name, None)
        else:
            bindings[name] = target
        seen.add(name)

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bind(node.name, None)
            continue
        if isinstance(node, ast.ImportFrom):
            base = name.split(".") if module.is_package else name.split(".")[:-1]
            source = node.module
            if node.level:
                source = ".".join([*base[: len(base) - node.level + 1], *filter(None, [node.module])])
            for alias in node.names:
                bind(alias.asname or alias.name, (source, alias.name))
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rebound = {node.name}
        elif isinstance(node, ast.Import):
            rebound = {(alias.asname or alias.name).split(".")[0] for alias in node.names}
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            rebound = {item.id for target in targets for item in ast.walk(target) if isinstance(item, ast.Name)}
        else:
            continue
        for rebound_name in rebound:
            bindings.pop(rebound_name, None)
            seen.add(rebound_name)

    # `__all__` must be one top-level literal of strings that nothing else in the module reads or changes.
    references = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "__all__"]
    literals = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if (
            [ast.unparse(target) for target in targets] == ["__all__"]
            and isinstance(node.value, (ast.List, ast.Tuple))
            and all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.value.elts)
        ):
            literals.append(node.value)
    if len(references) == len(literals) == 1:
        return ParsedModule(bindings, [item.value for item in literals[0].elts], dynamic_exports=False)
    return ParsedModule(bindings, [], dynamic_exports=bool(references))


def _resolve(bindings: Callable[[str], dict[str, Name | None] | None], start: Name) -> list[Name] | None:
    """Follow static re-exports to a class definition, returning every name visited."""
    path = [start]
    while True:
        module_bindings = bindings(path[-1][0])
        if module_bindings is None or path[-1][1] not in module_bindings:
            return None
        target = module_bindings[path[-1][1]]
        if target is None:
            return path
        if target in path:
            return None
        path.append(target)


def _public_exports(
    modules: Mapping[str, SourceModule], classes: set[Name], owners: Mapping[str, str] | None = None
) -> dict[Name, Name]:
    """Map each declared class to its one outermost public export in the class's own distribution."""
    owner = (owners or {}).get
    parsed: dict[str, ParsedModule] = {}

    def bindings(name: str) -> dict[str, Name | None] | None:
        if name not in modules:
            return None
        if name not in parsed:
            parsed[name] = _module_bindings(name, modules[name])
        return parsed[name].bindings

    paths = {}
    problems = []
    for module_name, module in modules.items():
        if not module.is_package:
            continue
        bindings(module_name)
        parsed_module = parsed[module_name]
        exported_names = list(parsed_module.bindings) if parsed_module.dynamic_exports else parsed_module.exports
        for exported_name in exported_names:
            path = _resolve(bindings, (module_name, exported_name))
            if path is None or path[-1] not in classes:
                continue
            declaration = ".".join(path[-1])
            if len(set(parsed_module.exports)) != len(parsed_module.exports):
                problems.append(f"{module_name}: duplicate names in __all__")
            elif parsed_module.dynamic_exports:
                problems.append(f"{module_name}: unsupported non-literal __all__ binds {declaration}")
            elif any(owner(name) != owner(path[-1][0]) for name, _ in path):
                problems.append(f"{module_name}.{exported_name}: cross-distribution re-export of {declaration}")
            else:
                paths[path[0]] = path

    selected = {}
    for declaration in sorted(classes):
        roots = sorted(
            candidate
            for candidate, path in paths.items()
            if path[-1] == declaration and not any(candidate in other[1:] for other in paths.values())
        )
        if len(roots) == 1:
            selected[declaration] = roots[0]
        else:
            problem = f"ambiguous public exports {roots}" if roots else "missing public export"
            problems.append(f"{'.'.join(declaration)}: {problem}")
    assert not problems, "; ".join(problems)
    return selected


def _public_operations() -> dict[tuple[str, str, str], Operation]:
    """Resolve opt-ins from SDK sources without package registration, as MCP does from installed wheels."""
    modules: dict[str, SourceModule] = {}
    owners: dict[str, str] = {}
    for manifest in MANIFESTS:
        project = tomllib.loads(manifest.read_text(encoding="utf-8"))["project"]
        distribution = re.sub(r"[-_.]+", "-", project["name"]).lower()
        source_root = manifest.parent / "src"
        distribution_modules = _source_modules(
            {
                path.relative_to(source_root): path.read_text(encoding="utf-8")
                for path in sorted(source_root.rglob("*.py"))
            }
        )
        assert not modules.keys() & distribution_modules.keys(), f"{distribution}: module owned by two distributions"
        modules.update(distribution_modules)
        owners.update(dict.fromkeys(distribution_modules, distribution))

    declared = {
        (module_name, class_name, method_name)
        for module_name, module in modules.items()
        for class_name, method_name in _declared_methods(module.source, module.location)
    }
    exports = _public_exports(modules, {(module_name, class_name) for module_name, class_name, _ in declared}, owners)
    operations = {}
    for module_name, class_name, method_name in declared:
        public_module, exported_name = exports[(module_name, class_name)]
        identity = (owners[module_name], exported_name, method_name)
        assert identity not in operations, f"Duplicate MCP identity: {identity}"
        operations[identity] = Operation(public_module, module_name, class_name, method_name)
    return operations


def test_every_opt_in_has_one_public_identity() -> None:
    operations = _public_operations()
    assert operations, "No SDK MCP opt-ins were found"
    for identity, operation in operations.items():
        client = getattr(importlib.import_module(operation.public_module), identity[1])
        assert (client.__module__, client.__qualname__) == (operation.module, operation.client), (
            f"{identity}: {operation.public_module}.{identity[1]} is not the declared class"
        )
        method = vars(client).get(operation.method)
        metadata = get_mcp_tool_metadata(method)
        assert isinstance(metadata, McpToolMetadata), f"{identity}: missing runtime metadata"
        assert method.__qualname__ == f"{operation.client}.{operation.method}", f"{identity}: unexpected definition"
        assert inspect.iscoroutinefunction(method), f"{identity}: expected an async instance method"
        description = metadata.description or inspect.getdoc(method)
        assert isinstance(description, str) and description.strip(), f"{identity}: missing description"

    expected = {(operation.public_module, identity[1], operation.method) for identity, operation in operations.items()}
    discovered = set()
    for public_module in {operation.public_module for operation in operations.values()}:
        module = importlib.import_module(public_module)
        for exported_name in module.__all__:
            client = getattr(module, exported_name, None)
            if inspect.isclass(client):
                discovered.update(
                    (public_module, exported_name, method_name)
                    for method_name, method in vars(client).items()
                    if get_mcp_tool_metadata(method) is not None
                )
    assert discovered == expected, f"Opt-ins without static mcp_tool declarations: {sorted(discovered - expected)}"


def test_public_opt_in_modules_import_without_optional_extras() -> None:
    script = """
        import importlib
        import importlib.abc
        import sys

        class WithoutOptionalExtras(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {
                    "aiohttp", "anywidget", "dotenv", "IPython", "ipykernel",
                    "PIL", "pyarrow", "pandas", "numpy", "plotly",
                }:
                    raise ModuleNotFoundError(
                        f"Optional dependency intentionally unavailable: {fullname}", name=fullname
                    )

        sys.meta_path.insert(0, WithoutOptionalExtras())
        for module_name in sys.argv[1:]:
            importlib.import_module(module_name)
    """
    modules = sorted({operation.public_module for operation in _public_operations().values()})
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *modules],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _example_modules(files: dict[str, str]) -> dict[str, SourceModule]:
    return _source_modules({Path(path): source for path, source in files.items()})


@pytest.mark.parametrize(
    "exports",
    [
        "__all__ = ['ExampleClient']",
        "__all__ = ('ExampleClient',)",
        "__all__: list[str] = ['ExampleClient']",
        "__all__: tuple[str, ...] = ('ExampleClient',)",
    ],
)
def test_static_exports_choose_the_outermost_public_module(exports: str) -> None:
    modules = _example_modules(
        {
            "evo/example/__init__.py": f"from .client import Client as ExampleClient\n{exports}",
            "evo/example/client/__init__.py": "from .api import Client\n__all__ = ['Client']",
            "evo/example/client/api.py": "class Client: pass",
        }
    )
    assert _public_exports(modules, {("evo.example.client.api", "Client")}) == {
        ("evo.example.client.api", "Client"): ("evo.example", "ExampleClient")
    }


@pytest.mark.parametrize("exports", ["['Client', 'Client']", "('Client', 'Client')"])
def test_static_exports_reject_duplicate_names(exports: str) -> None:
    modules = _example_modules(
        {
            "evo/example/__init__.py": f"from .api import Client\n__all__ = {exports}",
            "evo/example/api.py": "class Client: pass",
        }
    )
    with pytest.raises(AssertionError, match="__all__"):
        _public_exports(modules, {("evo.example.api", "Client")})


@pytest.mark.parametrize(
    ("imports", "definition"),
    [
        ("from .api import Client\nfrom .api import Client", "class Client: pass"),
        ("from .api import Client, Client", "class Client: pass"),
        ("from .api import Client\nClient = None\nfrom .api import Client", "class Client: pass"),
        ("Client = None\nfrom .api import Client", "class Client: pass"),
        ("from .api import Client", "class Client: pass\nclass Client: pass"),
    ],
)
def test_static_exports_reject_repeated_bindings(imports: str, definition: str) -> None:
    modules = _example_modules(
        {
            "evo/example/__init__.py": f"{imports}\n__all__ = ['Client']",
            "evo/example/api.py": definition,
        }
    )
    with pytest.raises(AssertionError, match="missing public export"):
        _public_exports(modules, {("evo.example.api", "Client")})


@pytest.mark.parametrize(
    ("files", "owners", "error"),
    [
        (
            {
                "evo/example/__init__.py": "from .api import Client\n__all__ = []",
                "evo/example/api.py": "class Client: pass",
            },
            None,
            "missing public export",
        ),
        (
            {
                "evo/example/__init__.py": "if True:\n    from .api import Client\n__all__ = ['Client']",
                "evo/example/api.py": "class Client: pass",
            },
            None,
            "missing public export",
        ),
        (
            {
                "evo/example/__init__.py": "from .api import Client\n__all__ = ['Client']",
                "evo/other/__init__.py": "from evo.example.api import Client\n__all__ = ['Client']",
                "evo/example/api.py": "class Client: pass",
            },
            None,
            "ambiguous public exports",
        ),
        (
            {
                "evo/example/__init__.py": ("from .api import Client, Client as Alias\n__all__ = ['Client', 'Alias']"),
                "evo/example/api.py": "class Client: pass",
            },
            None,
            "ambiguous public exports",
        ),
        (
            {
                "evo/example/__init__.py": "from .api import Client\n__all__ = ['Client']",
                "evo/other/__init__.py": "from evo.example import Client\n__all__ = ['Client']",
                "evo/example/api.py": "class Client: pass",
            },
            {"evo.example": "evo-example", "evo.example.api": "evo-example", "evo.other": "evo-other"},
            "cross-distribution re-export",
        ),
    ],
)
def test_static_exports_reject_missing_or_ambiguous_identities(
    files: dict[str, str], owners: dict[str, str] | None, error: str
) -> None:
    with pytest.raises(AssertionError, match=error):
        _public_exports(_example_modules(files), {("evo.example.api", "Client")}, owners)


@pytest.mark.parametrize(
    "extra_source",
    [
        "__all__ += []",
        "__all__.append('Client')",
        "exports = __all__\nexports.clear()",
        "__all__ = ['Client']",
        "def exports():\n    return __all__",
    ],
)
def test_static_exports_reject_modified_or_aliased_all(extra_source: str) -> None:
    modules = _example_modules(
        {
            "evo/example/__init__.py": f"from .api import Client\n__all__ = ['Client']\n{extra_source}",
            "evo/example/api.py": "class Client: pass",
        }
    )
    with pytest.raises(AssertionError, match="non-literal __all__"):
        _public_exports(modules, {("evo.example.api", "Client")})


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (
            "from evo.common.mcp import mcp_tool as tool\nclass Client:\n    @tool(effect='read')\n    async def read(self): pass",
            "canonical import",
        ),
        (
            "import evo.common.mcp\nclass Client:\n    @evo.common.mcp.mcp_tool(effect='read')\n    async def read(self): pass",
            "canonical import",
        ),
        ("class Client:\n    @mcp_tool(effect='read')\n    async def read(self): pass", "canonical import"),
        ("from evo.common.mcp import mcp_tool\n@mcp_tool(effect='read')\nasync def read(): pass", "async method"),
        (
            "from evo.common.mcp import mcp_tool\nclass Client:\n    @mcp_tool(effect='read')\n    def read(self): pass",
            "async method",
        ),
        (
            "from evo.common.mcp import mcp_tool\nclass Outer:\n    class Client:\n        @mcp_tool(effect='read')\n        async def read(self): pass",
            "module-level class",
        ),
        (
            "from evo.common.mcp import mcp_tool\nclass Client:\n    @mcp_tool(effect='read')\n    @mcp_tool(effect='read')\n    async def read(self): pass",
            "duplicate",
        ),
    ],
)
def test_static_audit_rejects_unreachable_or_noncanonical_decorators(source: str, error: str) -> None:
    with pytest.raises(AssertionError, match=error):
        _declared_methods(source, "example.py")


@pytest.mark.parametrize(
    ("source", "line"),
    [
        (
            "from evo.common.mcp import mcp_tool\n"
            "read_tool = mcp_tool(effect='read')\n"
            "class Client:\n"
            "    @read_tool\n"
            "    async def read(self): pass",
            2,
        ),
        ("from evo.common.mcp import mcp_tool\nalias = mcp_tool", 2),
        (
            "from functools import partial\nfrom evo.common.mcp import mcp_tool\n"
            "read_tool = partial(mcp_tool, effect='read')",
            3,
        ),
        ("from evo.common.mcp import mcp_tool\nmcp_tool(effect='read')", 2),
        ("from evo.common.mcp import mcp_tool\nmcp_tool = other_decorator", 2),
        ("from evo.common.mcp import mcp_tool as read_tool", 1),
        ("from .mcp import mcp_tool", 1),
        ("from . import mcp", 1),
        ("from ..common import mcp as metadata", 1),
        ("from ..common.mcp import *", 1),
        ("import evo.common.mcp as metadata", 1),
        ("from evo.common import mcp", 1),
        ("from evo.common.mcp import *", 1),
        ("x.mcp_tool(effect='read')", 1),
        ("match value:\n    case object(mcp_tool=read_tool): pass", 2),
        ("from evo.common.mcp import mcp_tool\nwrapper(callback=mcp_tool)", 2),
        ("def wrapper(mcp_tool): pass", 1),
        ("def mcp_tool(): pass", 1),
        ("from elsewhere import other as mcp_tool", 1),
        (
            "from evo.common.mcp import mcp_tool\n"
            "class Client:\n"
            "    @wrapper(mcp_tool(effect='read'))\n"
            "    async def read(self): pass",
            3,
        ),
    ],
)
def test_static_audit_rejects_indirect_references_without_other_opt_ins(source: str, line: int) -> None:
    with pytest.raises(AssertionError, match=rf"example\.py:{line}:"):
        _declared_methods(source, "example.py")


def test_static_audit_accepts_canonical_decorators_and_reexports() -> None:
    source = (
        "from evo.common.mcp import mcp_tool\n"
        "__all__ = ['mcp_tool', 'Client']\n"
        "class Client:\n"
        "    @mcp_tool(effect='read')\n"
        "    async def read(self): pass\n"
        "    @mcp_tool(effect='destructive')\n"
        "    async def update(self): pass"
    )
    assert _declared_methods(source, "example.py") == {("Client", "read"), ("Client", "update")}


def test_static_audit_accepts_keyword_labels() -> None:
    assert _declared_methods("settings = dict(mcp_tool=True)", "example.py") == set()


@pytest.mark.parametrize(
    "check",
    [test_every_opt_in_has_one_public_identity, test_public_opt_in_modules_import_without_optional_extras],
)
def test_completeness_checks_reject_pattern_alias_without_other_opt_ins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: Callable[[], None]
) -> None:
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text('[project]\nname = "evo-audit-example"\n', encoding="utf-8")
    module = tmp_path / "src/evo/audit_example/__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text(
        "import sys\n"
        "from evo.common.mcp import mcp_tool\n"
        "__all__ = ['Client']\n"
        "match sys.modules[__name__]:\n"
        "    case object(mcp_tool=read_tool):\n"
        "        pass\n"
        "class Client:\n"
        "    @read_tool(effect='read')\n"
        "    async def read(self) -> None:\n"
        "        '''Read a value.'''\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "MANIFESTS", [*MANIFESTS, manifest])
    expected_error = f"{module.relative_to(tmp_path / 'src')}:5: unsupported mcp_tool reference"
    with pytest.raises(AssertionError, match=f"^{re.escape(expected_error)}"):
        check()


def test_static_audit_exempts_only_the_metadata_definition() -> None:
    source = "def mcp_tool(): pass"
    assert _declared_methods(source, "evo/common/mcp.py") == set()
    with pytest.raises(AssertionError, match=r"evo/other/mcp\.py:1:"):
        _declared_methods(source, "evo/other/mcp.py")
