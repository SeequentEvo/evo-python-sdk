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


@pytest.fixture(scope="module")
def wheels(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("wheels")
    subprocess.run(["uv", "build", "--all-packages", "--wheel", "--out-dir", output], check=True)
    return output


@pytest.mark.parametrize("upgrade", [False, True], ids=["fresh", "upgrade"])
def test_consumer_install(wheels: Path, tmp_path: Path, upgrade: bool) -> None:
    env = tmp_path / "consumer"
    subprocess.run(["uv", "venv", "--python", sys.executable, env], check=True)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    install = ["uv", "pip", "install", "--python", python]
    previous = {"evo-sdk": "0.3.0", "evo-blockmodels": "0.11.1", "evo-objects": "0.12.1"}
    if upgrade:
        requirements = [f"{name}=={version}" for name, version in previous.items()]
        if sys.version_info < (3, 15):
            requirements.append("pyarrow==25.0.1")
        subprocess.run([*install, *requirements], check=True)

    # Install only the SDK directly so its metadata must pull in the required component versions.
    (sdk,) = wheels.glob("evo_sdk-*.whl")
    subprocess.run([*install, "--find-links", wheels, sdk], check=True)
    subprocess.run(["uv", "pip", "check", "--python", python], check=True)
    subprocess.run(
        [python, "-c", "import evo.blockmodels, evo.objects, evo.widgets, pyarrow"],
        cwd=tmp_path,
        check=True,
    )

    if not upgrade:
        return

    packages = subprocess.check_output(["uv", "pip", "list", "--python", python, "--format", "json"])
    installed = {package["name"]: package["version"] for package in json.loads(packages)}
    for name, version in previous.items():
        assert installed[name] != version

    if sys.version_info < (3, 15):
        assert installed["pyarrow"] == "25.0.1"
    else:
        # Older PyArrow wheels cannot be installed on 3.15. Check the resolver rejects the pin itself.
        conflict = subprocess.run(
            [*install, "--dry-run", "--find-links", wheels, sdk, "pyarrow==25.0.1"],
            capture_output=True,
            text=True,
        )
        assert conflict.returncode != 0
        assert "pyarrow>=26" in conflict.stderr, conflict.stderr
