"""Load frozen submission sources independently of the maintained implementation."""

import ast
import sys
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, NamedTuple

import jax

REFERENCE = Path(__file__).parent / "reference"


class Observation(NamedTuple):
    agents_view: jax.Array
    action_mask: jax.Array
    step_count: jax.Array


class ObservationGlobalState(NamedTuple):
    agents_view: jax.Array
    action_mask: jax.Array
    step_count: jax.Array
    global_state: jax.Array


@cache
def paper_reference() -> SimpleNamespace:
    """Redirect imports only; execute the archived environment and wrapper unchanged."""
    package_name = "_mars_paper_reference"
    package = ModuleType(package_name)
    package.__path__ = []
    sys.modules[package_name] = package
    loaded = {}
    for name in ("builtin_maps", "jax_utils", "aerojax_env", "scenarios", "mava_wrapper"):
        path = REFERENCE / f"{name}.py.txt"
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                if node.module == "aerojax" or node.module.startswith("aerojax."):
                    node.module = package_name + node.module[len("aerojax") :]
                elif node.module == "mava.types":
                    node.module = __name__
        module = ModuleType(f"{package_name}.{name}")
        sys.modules[module.__name__] = module
        exec(compile(tree, str(path), "exec"), module.__dict__)
        loaded[name] = module
        if name == "aerojax_env":
            package.AeroJAX = module.AeroJAX
    return SimpleNamespace(**loaded)


State = Any
