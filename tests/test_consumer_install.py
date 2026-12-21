#  Copyright © 2026 Bentley Systems, Incorporated
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import json
import subprocess
import sys
from pathlib import Path

import pytest

PREVIOUS_VERSIONS = {"evo-sdk": "0.3.0", "evo-blockmodels": "0.11.1", "evo-objects": "0.12.1"}


@pytest.fixture(scope="module")
def wheels(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("wheels")
    subprocess.run(["uv", "build", "--all-packages", "--wheel", "--out-dir", output], check=True)
    return output


@pytest.fixture(scope="module")
def sdk_wheel(wheels: Path) -> Path:
    (sdk,) = wheels.glob("evo_sdk-*.whl")
    return sdk


def _install_sdk(env: Path, sdk_wheel: Path, *requirements: str) -> Path:
    subprocess.run(["uv", "venv", "--python", sys.executable, env], check=True)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    install = ["uv", "pip", "install", "--python", python]
    if requirements:
        subprocess.run([*install, *requirements], check=True)

    # Install only the SDK directly so its metadata must pull in the required component versions.
    subprocess.run([*install, "--find-links", sdk_wheel.parent, sdk_wheel], check=True)
    return python


@pytest.fixture(scope="module")
def fresh_python(tmp_path_factory: pytest.TempPathFactory, sdk_wheel: Path) -> Path:
    return _install_sdk(tmp_path_factory.mktemp("fresh") / "consumer", sdk_wheel)


@pytest.fixture(scope="module")
def upgraded_python(tmp_path_factory: pytest.TempPathFactory, sdk_wheel: Path) -> Path:
    requirements = [f"{name}=={version}" for name, version in PREVIOUS_VERSIONS.items()]
    if sys.version_info < (3, 15):
        requirements.append("pyarrow==25.0.1")
    return _install_sdk(tmp_path_factory.mktemp("upgrade") / "consumer", sdk_wheel, *requirements)


@pytest.fixture(
    scope="module",
    params=[pytest.param("fresh_python", id="fresh"), pytest.param("upgraded_python", id="upgrade")],
)
def consumer_python(request: pytest.FixtureRequest) -> Path:
    return request.getfixturevalue(request.param)


def test_consumer_dependencies(consumer_python: Path) -> None:
    subprocess.run(["uv", "pip", "check", "--python", consumer_python], check=True)


@pytest.mark.parametrize(
    "module",
    [
        pytest.param("evo.blockmodels"),
        pytest.param("evo.objects"),
        pytest.param("evo.widgets"),
        pytest.param("pyarrow"),
    ],
)
def test_consumer_import(consumer_python: Path, tmp_path: Path, module: str) -> None:
    subprocess.run([consumer_python, "-c", f"import {module}"], cwd=tmp_path, check=True)


@pytest.fixture(scope="module")
def upgraded_versions(upgraded_python: Path) -> dict[str, str]:
    packages = subprocess.check_output(["uv", "pip", "list", "--python", upgraded_python, "--format", "json"])
    return {package["name"]: package["version"] for package in json.loads(packages)}


@pytest.mark.parametrize("package", [pytest.param(name) for name in PREVIOUS_VERSIONS])
def test_package_upgraded(upgraded_versions: dict[str, str], package: str) -> None:
    assert upgraded_versions[package] != PREVIOUS_VERSIONS[package]


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="PyArrow 25 has no Python 3.15 wheels")
def test_upgrade_preserves_pyarrow_pin(upgraded_versions: dict[str, str]) -> None:
    assert upgraded_versions["pyarrow"] == "25.0.1"


@pytest.mark.skipif(sys.version_info < (3, 15), reason="PyArrow 26 is required only on Python 3.15+")
def test_upgrade_rejects_incompatible_pyarrow_pin(upgraded_python: Path, sdk_wheel: Path) -> None:
    install = ["uv", "pip", "install", "--python", upgraded_python]
    conflict = subprocess.run(
        [*install, "--dry-run", "--find-links", sdk_wheel.parent, sdk_wheel, "pyarrow==25.0.1"],
        capture_output=True,
        text=True,
    )
    assert conflict.returncode != 0
    assert "pyarrow>=26" in conflict.stderr, conflict.stderr
