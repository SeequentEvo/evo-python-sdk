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

import asyncio
import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pandas as pd
import pytest

import evo.discovery

SAMPLES = Path(__file__).resolve().parents[1] / "workspaces" / "bonus"


def _load_sample(name, path):
    spec = importlib.util.spec_from_file_location(name, SAMPLES / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def admin_helper():
    return _load_sample("workspace_admin_helper", "admin-workspace-info/workspace_admin_helper.py")


@pytest.fixture(scope="module")
def workspace_utils():
    return _load_sample("workspace_utils", "move-objects/workspace_utils.py")


def test_workspace_title_escapes_default_and_selected_names(admin_helper, monkeypatch):
    monkeypatch.setattr(admin_helper, "display", lambda _: None)
    malicious_name = '!<img src=x onerror="alert(1)"> & workspace'
    users = pd.DataFrame(
        [
            {"Workspace": malicious_name, "Full Name": "A", "Email": "a", "User ID": "1", "Role": "owner"},
            {"Workspace": "Ordinary workspace", "Full Name": "B", "Email": "b", "User ID": "2", "Role": "owner"},
        ]
    )
    browser = admin_helper.UserBrowserWidget(users)

    assert browser._title.value == ("<b>!&lt;img src=x onerror=&quot;alert(1)&quot;&gt; &amp; workspace</b> — 1 user")
    browser._dropdown.value = "Ordinary workspace"
    assert browser._title.value == "<b>Ordinary workspace</b> — 1 user"
    browser._dropdown.value = malicious_name
    assert "&lt;img" in browser._title.value
    assert "<img" not in browser._title.value


def test_workspace_title_handles_empty_user_list(admin_helper, monkeypatch):
    monkeypatch.setattr(admin_helper, "display", lambda _: None)
    users = pd.DataFrame(columns=["Workspace", "Full Name", "Email", "User ID", "Role"])

    browser = admin_helper.UserBrowserWidget(users)

    assert browser._title.value == "<b>None</b> — 0 users"


def test_instance_details_escape_server_values(admin_helper, monkeypatch):
    monkeypatch.setattr(admin_helper, "build_img_widget", lambda _: admin_helper.widgets.Image())
    selector = admin_helper.InstanceSelectorWidget(None, None)
    instance = SimpleNamespace(
        id=UUID(int=1),
        display_name='<img src=x onerror="alert(1)">',
        hubs=[SimpleNamespace(url="https://example.test/?a=1&b=<tag>", code="test")],
    )
    selector._organizations = [instance]

    selector._on_org_changed({"new": instance.id})

    assert "<b>Instance:</b> &lt;img src=x onerror=&quot;alert(1)&quot;&gt;<br/>" in selector.info_display.value
    assert "<code>https://example.test/?a=1&amp;b=&lt;tag&gt;</code>" in selector.info_display.value
    assert selector.get_hub_url() == instance.hubs[0].url


def test_instance_error_escapes_server_text(admin_helper, monkeypatch):
    monkeypatch.setattr(admin_helper, "build_img_widget", lambda _: admin_helper.widgets.Image())
    connector = MagicMock()
    monkeypatch.setattr(admin_helper, "APIConnector", lambda *args: connector)
    client = SimpleNamespace(list_organizations=AsyncMock(side_effect=RuntimeError("<error & details>")))
    monkeypatch.setattr(evo.discovery, "DiscoveryAPIClient", lambda _: client)
    selector = admin_helper.InstanceSelectorWidget(None, None)

    asyncio.run(selector.refresh())

    assert "Error loading instances: &lt;error &amp; details&gt;" in selector.info_display.value


@pytest.mark.parametrize(
    ("name", "path", "expected_name", "expected_path"),
    [
        (
            '<img src=x onerror="alert(1)">.json',
            '/folder&name/<img src=x onerror="alert(1)">.json',
            "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;",
            "/folder&amp;name/&lt;img src=x onerror=&quot;alert(1)&quot;&gt;.json",
        ),
        ("Ordinary.json", "/folder/Ordinary.json", "Ordinary", "/folder/Ordinary.json"),
    ],
)
def test_object_details_escape_name_and_path(workspace_utils, name, path, expected_name, expected_path):
    selected = SimpleNamespace(
        id=UUID(int=1),
        name=name,
        path=path,
        schema_id=SimpleNamespace(classification="objects/pointset", sub_classification="<schema>"),
        version_id="<version&1>",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        modified_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    selector = workspace_utils.ObjectSelectorWidget(object_client=None)
    selector.all_objects = [selected]
    selector._update_filtered_objects()
    selector.object_selector.value = selected.id

    assert f"<b>Name:</b> {expected_name}<br/>" in selector.info_display.value
    assert f"<b>Path:</b> {expected_path}<br/>" in selector.info_display.value
    assert "&lt;schema&gt;" in selector.info_display.value
    assert "<b>Version:</b> &lt;version&amp;1&gt;<br/>" in selector.info_display.value
    assert "<img" not in selector.info_display.value


def test_operation_summary_escapes_both_workspace_names(workspace_utils):
    source = SimpleNamespace(id=UUID(int=1), display_name='<img src=x onerror="alert(1)">')
    target = SimpleNamespace(id=UUID(int=2), display_name="<target & workspace>")
    manager = SimpleNamespace(
        _workspace_selector=SimpleNamespace(selected=source.id, UNSELECTED=("Select workspace", None)),
        workspaces=[source, target],
    )
    selector = workspace_utils.TargetWorkspaceSelectorWidget(manager)
    asyncio.run(selector.refresh())

    selector.workspace_selector.value = target.id

    assert "<b>From:</b> &lt;img src=x onerror=&quot;alert(1)&quot;&gt;<br/>" in selector.info_display.value
    assert "<b>To:</b> &lt;target &amp; workspace&gt;<br/>" in selector.info_display.value
    assert "<b>Action:</b> Copy object<br/>" in selector.info_display.value

    selector.delete_original_checkbox.value = True
    assert "<b>Action:</b> Move object<br/>" in selector.info_display.value
    assert selector.get_selected_workspace_id() == target.id
