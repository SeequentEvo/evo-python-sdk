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

"""Helpers for the Evaluated Column: Fault Blocks on a Downhole Collection (Evo) notebook.

The notebook contains the workflow itself (hulls, point-in-volume tests, attribute creation and publishing). This module
holds the supporting pieces: listing and downloading Evo objects, naming the volumes of a geological model, the selector
widgets and the portal link.
"""

from __future__ import annotations

import copy

import ipywidgets as widgets
import numpy as np
import pandas as pd
from IPython.display import HTML, display

from evo.notebooks import FeedbackWidget

# Folders that only group the volumes of their parent (for example the "Output Volumes" folder of a fault block).
GENERIC_FOLDER_NAMES = {"output volumes"}

# The columns of location.distances of a downhole collection, in order.
DEPTH_COLUMNS = ("Final depth", "Target depth", "Current depth")


def strip_json(name: str) -> str:
    return name[: -len(".json")] if name.endswith(".json") else name


class FaultPatternHelper:
    """Lists and downloads the Evo objects used by the notebook."""

    def __init__(self, object_client, data_client):
        self.object_client = object_client
        self.data_client = data_client

    async def list_objects(self, sub_classification: str):
        """List the objects of one schema type (any version) in the workspace, sorted by path."""
        # Evo filters on the schema ID with a "like:" pattern, which also matches any schema version.
        objects = await self.object_client.list_all_objects(schema_id=[f"like:*{sub_classification}*"])
        return sorted(
            (obj for obj in objects if obj.schema_id.sub_classification == sub_classification),
            key=lambda obj: obj.path.lower(),
        )

    async def download_object(self, obj) -> dict:
        """Download the JSON definition of an object (a copy that can be edited and published)."""
        downloaded = await self.object_client.download_object_by_id(object_id=obj.id, version=obj.version_id)
        return copy.deepcopy(downloaded.as_dict())

    async def download_dataframe(self, obj, table_info: dict, description: str) -> pd.DataFrame:
        """Download one Parquet table referenced by an object."""
        table = await self.data_client.download_table(
            object_id=obj.id, version_id=obj.version_id, table_info=table_info, fb=FeedbackWidget(description)
        )
        return table.to_pandas()

    async def download_collars(self, obj, body: dict) -> pd.DataFrame:
        """Download the hole IDs, collar coordinates and hole depths of a downhole collection (one row per hole)."""
        location = body["location"]
        name = strip_json(obj.name)
        collars = await self.download_dataframe(obj, location["coordinates"], f"Downloading collars of '{name}'")
        hole_id_table = await self.download_dataframe(obj, location["hole_id"]["table"], "Downloading hole ID table")
        hole_id_values = await self.download_dataframe(obj, location["hole_id"]["values"], "Downloading hole IDs")

        # Row i of the coordinates belongs to the hole whose hole_id value is in row i.
        hole_id_lookup = dict(zip(hole_id_table.iloc[:, 0], hole_id_table.iloc[:, 1]))
        holes = pd.DataFrame(
            {
                "Hole ID": [hole_id_lookup.get(key, "") for key in hole_id_values.iloc[:, 0]],
                "X": collars.iloc[:, 0].to_numpy(dtype=np.float64),
                "Y": collars.iloc[:, 1].to_numpy(dtype=np.float64),
                "Z": collars.iloc[:, 2].to_numpy(dtype=np.float64),
            }
        )

        # location.distances has one row per hole and the columns final, target and current depth.
        if "distances" in location:
            distances = await self.download_dataframe(obj, location["distances"], f"Downloading depths of '{name}'")
            for column, label in zip(distances.columns[:3], DEPTH_COLUMNS):
                holes[label] = distances[column].to_numpy(dtype=np.float64)
        return holes

    async def download_model_mesh(self, obj, body: dict) -> dict:
        """Download the shared triangle mesh (vertices, triangle indices and part chunks) of a geological model."""
        name = strip_json(obj.name)
        geometry = body.get("triangle_geometry") or {}
        triangles = geometry.get("triangles") or {}
        parts = geometry.get("parts") or {}
        if "vertices" not in triangles or "indices" not in triangles or "chunks" not in parts:
            raise ValueError(f"Model '{name}' does not contain triangles and parts.")

        async def array(table_info, description, dtype):
            return (await self.download_dataframe(obj, table_info, description)).to_numpy(dtype)

        mesh = {
            "name": name,
            "vertices": await array(triangles["vertices"], f"Downloading vertices of '{name}'", np.float64),
            "indices": await array(triangles["indices"], f"Downloading triangles of '{name}'", np.int64),
            "chunks": await array(parts["chunks"], f"Downloading parts of '{name}'", np.int64),
            # Optional: when present, a chunk refers to rows of this array instead of rows of the triangle indices.
            "triangle_indices": None,
        }
        if "triangle_indices" in parts:
            mesh["triangle_indices"] = (
                await array(parts["triangle_indices"], f"Downloading part triangles of '{name}'", np.int64)
            ).ravel()
        return mesh

    @staticmethod
    def list_volumes(body: dict) -> list[dict]:
        """List the volumes of a geological model, each named after the folder it is in."""
        volumes = body.get("volumes") or []
        if not volumes:
            raise RuntimeError("The geological model has no volumes. Pick a model that contains volumes.")

        folder_paths = {}
        FaultPatternHelper._collect_volume_folders(body.get("folders") or [], [], folder_paths)

        entries = []
        for number, volume in enumerate(volumes):
            names = [n for n in folder_paths.get(number, []) if n.strip().lower() not in GENERIC_FOLDER_NAMES]
            entries.append(
                {
                    "volume_number": number,
                    "label": names[-1] if names else volume.get("name") or f"Volume {number}",
                    "folder": " / ".join(folder_paths.get(number, [])),
                    "feature": volume.get("feature", ""),
                    "parts": [(part["index"], bool(part.get("reversed", False))) for part in volume.get("parts", [])],
                }
            )

        # Two volumes must not get the same name.
        label_counts = pd.Series([entry["label"] for entry in entries]).value_counts()
        for entry in entries:
            if label_counts[entry["label"]] > 1:
                entry["label"] = f"{entry['label']} #{entry['volume_number']}"
        return entries

    @staticmethod
    def _collect_volume_folders(items, path, found):
        # Walk the folder tree and remember the folder path of every volume index.
        for item in items:
            if "volume_index" in item:
                found[item["volume_index"]] = path
            if "items" in item:
                FaultPatternHelper._collect_volume_folders(item["items"], path + [item["name"]], found)

    @staticmethod
    def part_triangles(mesh: dict, part_index: int) -> np.ndarray:
        """The triangle indices (one row per triangle) that belong to one part of the mesh."""
        if part_index >= len(mesh["chunks"]):
            raise ValueError(
                f"Part {part_index} does not exist in model '{mesh['name']}' ({len(mesh['chunks'])} parts)."
            )
        offset, count = mesh["chunks"][part_index]
        if mesh["triangle_indices"] is not None:
            return mesh["indices"][mesh["triangle_indices"][offset : offset + count]]
        return mesh["indices"][offset : offset + count]

    @staticmethod
    def build_portal_url(object_metadata) -> None:
        """Display a link to view the object in the Evo Portal."""
        env = object_metadata.environment
        hub_name = env.hub_url.split("://")[1].split(".")[0]
        url = f"https://evo.seequent.com/{env.org_id}/workspaces/{hub_name}/{env.workspace_id}/viewer?id={object_metadata.id}"
        display(HTML(f'<a href="{url}" target="_blank">View object in the Evo Portal</a>'))


class ObjectSelectorWidget(widgets.VBox):
    """A dropdown listing Evo objects. Read the choice from ``selected``."""

    def __init__(self, objects, description: str):
        self._dropdown = widgets.Dropdown(
            options=[(f"{obj.path}  ({obj.id})", obj) for obj in objects],
            description=description,
            style={"description_width": "150px"},
            layout=widgets.Layout(width="90%"),
        )
        super().__init__([self._dropdown])

    @property
    def selected(self):
        return self._dropdown.value


class VolumeSelectorWidget(widgets.VBox):
    """A checkbox for each volume, plus a "Select all" toggle. Read the choice from ``selected_volumes``."""

    def __init__(self, volume_entries: list[dict]):
        self._entries = volume_entries
        self._checkboxes = [
            widgets.Checkbox(
                value=False,
                description=f"{entry['label']}  (volume #{entry['volume_number']}, {entry['feature']})",
                indent=False,
                layout=widgets.Layout(width="90%"),
            )
            for entry in volume_entries
        ]
        self._select_all = widgets.Checkbox(value=False, description="Select all", indent=False)
        self._label = widgets.Label()

        self._select_all.observe(self._toggle_all, names="value")
        for checkbox in self._checkboxes:
            checkbox.observe(self._update_label, names="value")
        self._update_label()

        super().__init__(
            [
                widgets.HBox([self._select_all, self._label]),
                widgets.VBox(
                    self._checkboxes,
                    layout=widgets.Layout(
                        max_height="300px", overflow="auto", border="1px solid lightgray", padding="4px"
                    ),
                ),
            ]
        )

    def _toggle_all(self, change):
        for checkbox in self._checkboxes:
            checkbox.value = change["new"]

    def _update_label(self, _=None):
        selected = sum(checkbox.value for checkbox in self._checkboxes)
        self._label.value = f"{selected} of {len(self._checkboxes)} volumes selected"

    @property
    def selected_volumes(self) -> list[dict]:
        return [entry for entry, checkbox in zip(self._entries, self._checkboxes) if checkbox.value]


class AttributeOptionsWidget(widgets.VBox):
    """The name of the new attribute, the hole rule (collar or majority length) and the vertical line option.

    ``depth_columns`` are the columns that can hold the hole depth for the majority length rule. The first one is
    pre-selected, and then the majority length rule is the default.
    """

    RULES = [
        ("Collar: the volume that contains the collar coordinates", "collar"),
        ("Majority length: the volume that contains most of the hole", "majority"),
    ]

    def __init__(self, depth_columns=(), default_name: str = "Fault_Block"):
        style = {"description_width": "150px"}
        self._name = widgets.Text(
            value=default_name, description="Attribute name:", style=style, layout=widgets.Layout(width="50%")
        )
        depth_guess = next(iter(depth_columns), None)
        self._rule = widgets.Dropdown(
            options=self.RULES,
            value="majority" if depth_guess is not None else "collar",
            description="Hole rule:",
            style=style,
            layout=widgets.Layout(width="70%"),
        )
        self._depth = widgets.Dropdown(
            options=[("Select a column...", None)] + [(str(column), column) for column in depth_columns],
            value=depth_guess,
            description="Hole depth column:",
            style=style,
            layout=widgets.Layout(width="50%"),
        )
        self._vertical_line = widgets.Checkbox(
            value=True, description="Use vertical line for collars above a volume", indent=False
        )
        self._rule.observe(self._update_depth, names="value")
        self._update_depth()
        super().__init__([self._name, self._rule, self._depth, self._vertical_line])

    def _update_depth(self, _=None):
        self._depth.layout.display = None if self._rule.value == "majority" else "none"

    @property
    def attribute_name(self) -> str:
        return self._name.value.strip()

    @property
    def rule(self) -> str:
        """``"collar"`` or ``"majority"``."""
        return self._rule.value

    @property
    def depth_column(self):
        """The hole depth column (only used by the majority length rule)."""
        if self.rule == "majority" and self._depth.value is None:
            raise ValueError("Select the hole depth column for the majority length rule.")
        return self._depth.value

    @property
    def use_vertical_line(self) -> bool:
        return self._vertical_line.value
