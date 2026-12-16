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

"""Typed access for block model reports.

Reports provide resource estimation summaries for block models, allowing you to
calculate tonnages, grades, and metal content by category (e.g., geological domains).

Reports require:
1. Columns to have units set (e.g., grade in g/t, density in t/m³)
2. At least one category column for grouping (e.g., domain, rock type)

Reports can optionally be restricted to the blocks inside or outside a closed triangle
mesh by setting a `VolumeFilter`. Volume filters are a preview feature of the Block Model
API, so reports that use them must be created or listed with ``preview=True``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

import pandas as pd

from evo.common import IContext, IFeedback
from evo.common.utils import NoFeedback

from .._utils import extract_payload
from ..client import BlockModelAPIClient
from ..endpoints.models import (
    CreateReportNullValuesPolicy,
    CreateReportSpecification,
    Mesh,
    ReportAggregation,
    ReportCategory,
    ReportCell,
    ReportCellStatus,
    ReportColumn,
    ReportingJobSpec,
    ReportRunResult,
    ReportSpecificationWithJobUrl,
    ReportSpecificationWithLastRunInfo,
    UpdateReportSpecification,
    VolumeFilterBlockInclusion,
    VolumeFilterExpressionInput,
    VolumeFilterOptionsInput,
    VolumeFilterOptionsOutput,
)
from ..endpoints.models import (
    ReportResult as APIReportResult,
)
from ..endpoints.models import (
    SpatialRelation as APISpatialRelation,
)
from ..endpoints.models import (
    VolumeFilter as APIVolumeFilter,
)

__all__ = [
    "Aggregation",
    "MassUnits",
    "NullValuesPolicy",
    "Report",
    "ReportCategorySpec",
    "ReportCell",
    "ReportCellStatus",
    "ReportColumnSpec",
    "ReportResult",
    "ReportSpecificationData",
    "SpatialRelation",
    "VolumeFilter",
]

TRIANGLE_MESH_SUB_CLASSIFICATION = "triangle-mesh"


class Aggregation(str, Enum):
    """Aggregation methods for report columns.

    Use these values for the `aggregation` parameter in `ReportColumnSpec`.

    Example::

        >>> col = ReportColumnSpec(
        ...     column_name="Au",
        ...     aggregation=Aggregation.MASS_AVERAGE,
        ...     output_unit_id="g/t",
        ... )
    """

    SUM = "SUM"
    """Sum of values - use for metal content, volume, tonnage, etc."""

    MASS_AVERAGE = "MASS_AVERAGE"
    """Mass-weighted average - use for grades, densities, quality metrics, etc."""


class NullValuesPolicy(str, Enum):
    """How a report treats blocks with null values in a report column.

    Use these values for the `null_values_policy` parameter in `ReportSpecificationData`
    and `Report.update()`.
    """

    MARK_AS_INVALID = "MARK_AS_INVALID"
    """Mark the affected report cells as invalid. This is the service default for new reports."""

    IGNORE_VALUE = "IGNORE_VALUE"
    """Skip the null value, but keep the block in the other columns."""

    ZERO = "ZERO"
    """Treat null values as zero."""

    IGNORE_BLOCK = "IGNORE_BLOCK"
    """Deprecated. Skip the whole block. Existing reports may still use it, but it can't be set."""


def _check_null_values_policy(policy: NullValuesPolicy | str) -> NullValuesPolicy:
    policy = NullValuesPolicy(policy)
    if policy is NullValuesPolicy.IGNORE_BLOCK:
        raise ValueError("NullValuesPolicy.IGNORE_BLOCK is deprecated and can't be set on a report")
    return policy


@dataclass(frozen=True, kw_only=True)
class ReportColumnSpec:
    """Specification for a column in a report.

    :param column_name: The name of the column in the block model.
    :param aggregation: How to aggregate the column values. Use `Aggregation` enum:
        - `Aggregation.MASS_AVERAGE` - Mass-weighted average (for grades)
        - `Aggregation.SUM` - Sum of values (for metal content)
    :param label: Display label for the column in the report.
    :param output_unit_id: Unit ID for the output values. Defaults to the column's own unit.
        Set it to convert the output to a compatible unit, using `Units` class constants:
        - `Units.GRAMS_PER_TONNE` - g/t (grades)
        - `Units.PERCENT` - % (grades)
        - `Units.PPM` - ppm (grades)
        - `Units.KILOGRAMS` - kg (metal content)
        - `Units.TONNES` - t (metal content)
        - `Units.TROY_OUNCES` - oz_tr (metal content)

    Example::

        >>> from evo.blockmodels import Units
        >>> from evo.blockmodels.typed import Aggregation, ReportColumnSpec
        >>>
        >>> # For grade columns, use MASS_AVERAGE
        >>> grade_col = ReportColumnSpec(
        ...     column_name="Au",
        ...     aggregation=Aggregation.MASS_AVERAGE,
        ...     label="Au Grade",
        ...     output_unit_id=Units.GRAMS_PER_TONNE,
        ... )
        >>> # For metal content columns, use SUM
        >>> metal_col = ReportColumnSpec(
        ...     column_name="Au_metal",
        ...     aggregation=Aggregation.SUM,
        ...     label="Au Metal",
        ...     output_unit_id=Units.KILOGRAMS,
        ... )
    """

    column_name: str
    aggregation: Aggregation = Aggregation.SUM
    label: str | None = None
    output_unit_id: str | None = None

    def _get_label(self) -> str:
        """Get the label, defaulting to column_name if not set."""
        return self.label or self.column_name


@dataclass(frozen=True, kw_only=True)
class ReportCategorySpec:
    """Specification for a category column in a report.

    Category columns are used to group blocks for reporting (e.g., by domain, rock type).

    :param column_name: The name of the category column in the block model.
    :param label: Display label for the category in the report.
    :param values: Optional list of category values to include. If None, all values are included.
    """

    column_name: str
    label: str | None = None
    values: list[str] | None = None

    def _get_label(self) -> str:
        """Get the label, defaulting to column_name if not set."""
        return self.label or self.column_name


class MassUnits:
    """Common mass unit IDs for reports.

    Use these constants for the `mass_unit_id` parameter in `ReportSpecificationData`.

    Example::

        >>> report_data = ReportSpecificationData(
        ...     name="My Report",
        ...     columns=[...],
        ...     mass_unit_id=MassUnits.TONNES,
        ... )
    """

    TONNES = "t"
    """Metric tonnes"""

    KILOGRAMS = "kg"
    """Kilograms"""

    GRAMS = "g"
    """Grams"""

    OUNCES = "oz"
    """Troy ounces"""

    POUNDS = "lb"
    """Pounds"""


class SpatialRelation(str, Enum):
    """Which blocks a `VolumeFilter` keeps, relative to its mesh."""

    INSIDE = "INSIDE"
    """Keep blocks whose centroid is inside the mesh."""

    OUTSIDE = "OUTSIDE"
    """Keep blocks whose centroid is outside the mesh."""


@dataclass(frozen=True, kw_only=True)
class VolumeFilter:
    """Restrict a report to the blocks inside or outside a closed triangle mesh.

    A block is included when its centroid satisfies the relation. The single mesh must be a
    closed, non-self-intersecting ``triangle-mesh`` geoscience object in the same
    workspace as the block model, with the same coordinate reference system. The Block
    Model Service checks this when the report runs.

    Volume filters are a preview feature of the Block Model API. Create, list or update
    reports that use them with ``preview=True``.

    :param mesh_id: UUID of the triangle mesh geoscience object.
    :param relation: Whether to keep blocks inside or outside the mesh.
    :param mesh_version_id: Version of the mesh to use. If omitted, each run uses the latest
        version, and the result records the version that was used.

    Example::

        >>> objects = await object_client.list_all_objects()
        >>> meshes = [o for o in objects if o.schema_id.sub_classification == "triangle-mesh"]
        >>> volume_filter = VolumeFilter.from_object(meshes[0], relation=SpatialRelation.INSIDE)
    """

    mesh_id: UUID
    relation: SpatialRelation = SpatialRelation.INSIDE
    mesh_version_id: str | None = None
    _workspace_id: UUID | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_object(
        cls,
        obj: Any,
        relation: SpatialRelation = SpatialRelation.INSIDE,
        pin_version: bool = False,
    ) -> VolumeFilter:
        """Create a volume filter from a geoscience object.

        Accepts anything that exposes geoscience object metadata, for example an
        ``ObjectMetadata`` from ``ObjectAPIClient.list_objects()``, a ``DownloadedObject``,
        a typed geoscience object, or an ``ObjectReference`` that contains an object ID.

        :param obj: The triangle mesh object, its metadata, or a reference to it.
        :param relation: Whether to keep blocks inside or outside the mesh.
        :param pin_version: If True, always use the object's current version. If False,
            each run uses the latest version of the mesh.
        :return: A volume filter for the object.
        :raises ValueError: If the object isn't a triangle mesh, or no object ID is available.
        """
        metadata = getattr(obj, "metadata", obj)

        object_id = getattr(metadata, "id", None) or getattr(metadata, "object_id", None)
        if object_id is None:
            raise ValueError("Cannot create a volume filter: the object has no object ID")

        schema = getattr(metadata, "schema_id", None)
        sub_classification = getattr(schema, "sub_classification", None)
        if sub_classification is not None and sub_classification != TRIANGLE_MESH_SUB_CLASSIFICATION:
            raise ValueError(
                f"Volume filters require a '{TRIANGLE_MESH_SUB_CLASSIFICATION}' object, "
                f"but object {object_id} is a '{sub_classification}'"
            )

        environment = getattr(metadata, "environment", None)
        workspace_id = getattr(environment, "workspace_id", None) or getattr(metadata, "workspace_id", None)

        return cls(
            mesh_id=UUID(str(object_id)),
            relation=SpatialRelation(relation),
            mesh_version_id=getattr(metadata, "version_id", None) if pin_version else None,
            _workspace_id=workspace_id,
        )

    def _check_workspace(self, workspace_id: UUID) -> None:
        if self._workspace_id is not None and self._workspace_id != workspace_id:
            raise ValueError(
                f"Volume filter mesh {self.mesh_id} is in workspace {self._workspace_id}, "
                f"but the block model is in workspace {workspace_id}. The mesh must be in the same workspace."
            )

    def _to_api(self) -> VolumeFilterOptionsInput:
        return VolumeFilterOptionsInput(
            volume_filter=VolumeFilterExpressionInput(
                APIVolumeFilter(
                    mesh=Mesh(geoscience_object_id=self.mesh_id, geoscience_version_id=self.mesh_version_id),
                    spatial_relation=APISpatialRelation(self.relation.value),
                )
            ),
            volume_filter_block_inclusion=VolumeFilterBlockInclusion.CENTROID_IN,
        )

    @classmethod
    def _from_api(cls, options: VolumeFilterOptionsOutput | None) -> VolumeFilter | None:
        if options is None:
            return None
        expression = options.volume_filter.root
        if not isinstance(expression, APIVolumeFilter) or expression.mesh.selector is not None:
            raise NotImplementedError(
                "This report uses a volume filter expression (a group of meshes or a nested mesh selector) "
                "that this version of evo-blockmodels doesn't support."
            )
        return cls(
            mesh_id=expression.mesh.geoscience_object_id,
            relation=SpatialRelation(expression.spatial_relation.value),
            mesh_version_id=expression.mesh.geoscience_version_id,
        )


@dataclass(frozen=True, kw_only=True)
class ReportSpecificationData:
    """Data for creating a report specification.

    A report specification defines how to calculate resource estimates from a block model.
    It includes which columns to report on, how to categorize blocks, and density/mass settings.

    :param name: The name of the report.
    :param columns: List of columns to include in the report with their aggregation settings.
        Use `ReportColumnSpec` to define each column.
    :param mass_unit_id: Unit ID for mass output. Common values:
        - "t" (tonnes) - use `MassUnits.TONNES`
        - "kg" (kilograms) - use `MassUnits.KILOGRAMS`
        - "oz" (ounces) - use `MassUnits.OUNCES`
    :param categories: List of category columns for grouping blocks.
        Use `ReportCategorySpec` to define each category.
    :param description: Optional description of the report.
    :param density_value: Fixed density value (requires `density_unit_id`).
        Do NOT use with `density_column_name`.
    :param density_unit_id: Unit ID for fixed density (e.g., "t/m3").
        Only use with `density_value`, NOT with `density_column_name`.
    :param density_column_name: Name of the column containing block densities.
        Do NOT use with `density_value` or `density_unit_id`.
    :param cutoff_column_name: Name of the column to use for cut-off evaluation.
    :param cutoff_values: List of cut-off values to evaluate.
    :param autorun: Whether to automatically run the report when block model is updated.
    :param run_now: Whether to run the report immediately after creation.
    :param volume_filter: Optional `VolumeFilter` that restricts the report to blocks inside or
        outside a triangle mesh. Requires ``preview=True`` when creating the report.
    :param null_values_policy: How to treat null values in report columns. Use `NullValuesPolicy`.
        Defaults to the service default (`NullValuesPolicy.MARK_AS_INVALID`).

    Example with density column::

        >>> data = ReportSpecificationData(
        ...     name="Gold Resource Report",
        ...     columns=[
        ...         ReportColumnSpec(
        ...             column_name="Au",
        ...             aggregation="MASS_AVERAGE",  # Use for grades
        ...             label="Au Grade",
        ...             output_unit_id="g/t",
        ...         ),
        ...     ],
        ...     categories=[
        ...         ReportCategorySpec(column_name="domain", label="Domain"),
        ...     ],
        ...     mass_unit_id=MassUnits.TONNES,
        ...     density_column_name="density",  # Unit comes from column
        ... )

    Example with fixed density::

        >>> data = ReportSpecificationData(
        ...     name="Gold Resource Report",
        ...     columns=[...],
        ...     categories=[...],
        ...     mass_unit_id=MassUnits.TONNES,
        ...     density_value=2.7,  # Fixed density
        ...     density_unit_id="t/m3",  # Required with density_value
        ... )
    """

    name: str
    columns: list[ReportColumnSpec]
    mass_unit_id: str

    categories: list[ReportCategorySpec] = field(default_factory=list)
    description: str | None = None
    density_value: float | None = None
    density_unit_id: str | None = None
    density_column_name: str | None = None
    cutoff_column_name: str | None = None
    cutoff_values: list[float] | None = None
    autorun: bool = True
    run_now: bool = True
    volume_filter: VolumeFilter | None = None
    null_values_policy: NullValuesPolicy | None = None


@dataclass(frozen=True, kw_only=True)
class ReportResult:
    """A result from running a report.

    Contains the calculated values for each category and cut-off combination.
    ``volume_filter`` is the filter that was applied to this run, including the mesh version
    that was used. ``warnings`` lists problems found while calculating the result, such as a
    volume filter that excluded every block.
    """

    result_uuid: UUID
    report_specification_uuid: UUID
    block_model_uuid: UUID
    version_id: int
    version_uuid: UUID | None
    created_at: datetime
    categories: list[dict[str, Any]]
    columns: list[dict[str, Any]]
    result_sets: list[dict[str, Any]]
    volume_filter: VolumeFilter | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def _from_api_result(cls, result: APIReportResult) -> ReportResult:
        """Create a ReportResult from an API response."""
        return cls(
            result_uuid=result.report_result_uuid,
            report_specification_uuid=result.report_specification_uuid,
            block_model_uuid=result.bm_uuid,
            version_id=result.version_id,
            version_uuid=result.version_uuid,
            created_at=result.report_result_created_at,
            categories=[cat.model_dump() for cat in result.categories],
            columns=[col.model_dump() for col in result.value_columns],
            result_sets=[rs.model_dump() for rs in result.result_sets],
            volume_filter=VolumeFilter._from_api(result.volume_filter_options),
            warnings=[warning.model_dump(mode="json") for warning in result.warnings],
        )

    def to_dataframe(self, include_status: bool = False) -> pd.DataFrame:
        """Convert the report result to a pandas DataFrame.

        Returns a DataFrame with one row per category/cut-off combination,
        containing the aggregated values for each report column.

        Each cell in the report is a `ReportCell` (`{"value": ..., "status": ...}`).
        By default only the numeric ``value`` is placed in the DataFrame (with
        ``None`` where a value could not be aggregated), keeping the output the
        same shape as previous SDK versions. Set ``include_status=True`` to add a
        companion ``"{column}:status"`` column exposing each cell's status. The
        ``:`` separator is used because it can never appear in a column's label:
        Block Model Service column/group titles cannot contain ``:``, and
        qualified (grouped) titles are joined with ``▸`` instead, so the
        companion column name can never collide with a real column.

        :param include_status: When True, add a status column alongside each value
            column.
        :return: DataFrame with report results.
        """
        rows = []
        column_labels = [col.get("label", f"Column {i}") for i, col in enumerate(self.columns)]

        for result_set in self.result_sets:
            cutoff = result_set.get("cutoff_value")
            for row_data in result_set.get("rows", []):
                row = {"cutoff": cutoff}
                # Add category values
                cat_values = row_data.get("categories", [])
                for i, cat in enumerate(self.categories):
                    cat_label = cat.get("label", f"Category {i}")
                    row[cat_label] = cat_values[i] if i < len(cat_values) else None
                # Add column values
                values = row_data.get("values", [])
                for label, cell in zip(column_labels, values, strict=True):
                    row[label] = cell["value"]
                    if include_status:
                        row[f"{label}:status"] = cell["status"]
                rows.append(row)

        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        """Return a string representation of the report result."""
        df = self.to_dataframe()
        volume_filter = f", volume_filter={self.volume_filter!r}" if self.volume_filter else ""
        warnings = f", warnings={len(self.warnings)}" if self.warnings else ""
        return (
            f"ReportResult(version={self.version_id}, "
            f"created={self.created_at.strftime('%Y-%m-%d %H:%M:%S')}, "
            f"rows={len(df)}{volume_filter}{warnings})\n{df.to_string()}"
        )


def _units_by_column_id(columns: Iterable[Any]) -> dict[UUID, str | None]:
    # Key by column ID, as column titles are only unique within a group.
    units = {}
    for col in columns:
        try:
            units[UUID(col.col_id)] = col.unit_id
        except ValueError:
            pass  # System columns (e.g. "i", "x") don't have UUIDs
    return units


async def _latest_column_units(client: BlockModelAPIClient, block_model_uuid: UUID) -> dict[UUID, str | None]:
    versions = await client.list_versions(block_model_uuid)
    if not versions:
        return {}
    return _units_by_column_id(versions[0].columns)


class Report:
    """A typed wrapper for block model report specifications.

    Reports provide resource estimation summaries for block models. They calculate
    tonnages, grades, and metal content grouped by categories (e.g., geological domains).

    Example usage:

        # Create a report from a block model
        report = await block_model.create_report(ReportSpecificationData(
            name="Resource Report",
            columns=[ReportColumnSpec(column_name="Au", output_unit_id="g/t")],
            categories=[ReportCategorySpec(column_name="domain")],
            mass_unit_id="t",
            density_value=2.7,
            density_unit_id="t/m3",
        ))

        # Pretty-print shows BlockSync link
        report

        # Get the latest result
        result = await report.get_latest_result()
        df = result.to_dataframe()
    """

    def __init__(
        self,
        context: IContext,
        block_model_uuid: UUID,
        specification: ReportSpecificationWithLastRunInfo | ReportSpecificationWithJobUrl,
        block_model_name: str | None = None,
        preview: bool = False,
    ) -> None:
        """Initialize a Report instance.

        :param context: The context containing environment, connector, and cache.
        :param block_model_uuid: The UUID of the block model this report is for.
        :param specification: The report specification from the API.
        :param block_model_name: The name of the block model (for display purposes).
        :param preview: Whether to send the ``API-Preview: opt-in`` header with report requests.
            Required for reports that use a volume filter.
        """
        self._context = context
        self._block_model_uuid = block_model_uuid
        self._specification = specification
        self._block_model_name = block_model_name
        self._preview = preview

    @property
    def id(self) -> UUID:
        """The unique identifier of the report specification."""
        return self._specification.report_specification_uuid

    @property
    def name(self) -> str:
        """The name of the report."""
        return self._specification.name

    @property
    def description(self) -> str | None:
        """The description of the report."""
        return self._specification.description

    @property
    def block_model_uuid(self) -> UUID:
        """The UUID of the block model this report is for."""
        return self._block_model_uuid

    @property
    def revision(self) -> int:
        """The revision number of the report specification."""
        return self._specification.revision

    @property
    def volume_filter(self) -> VolumeFilter | None:
        """The volume filter applied when this report runs, or None if the report isn't filtered."""
        return VolumeFilter._from_api(self._specification.volume_filter_options)

    @property
    def null_values_policy(self) -> NullValuesPolicy | None:
        """How this report treats null values in report columns."""
        policy = self._specification.null_values_policy
        if policy is None:
            return None
        return NullValuesPolicy(policy.value if isinstance(policy, Enum) else policy)

    def _get_client(self) -> BlockModelAPIClient:
        """Get a BlockModelAPIClient for the current context."""

        return BlockModelAPIClient.from_context(self._context, preview=self._preview)

    @classmethod
    async def create(
        cls,
        context: IContext,
        block_model_uuid: UUID,
        data: ReportSpecificationData,
        column_id_map: dict[str, UUID],
        fb: IFeedback = NoFeedback,
        block_model_name: str | None = None,
        preview: bool = False,
        column_unit_map: Mapping[UUID, str | None] | None = None,
    ) -> Report:
        """Create a new report specification.

        Use this directly for block models that the typed block model classes don't support,
        such as sub-blocked models.

        :param context: The context containing environment, connector, and cache.
        :param block_model_uuid: The UUID of the block model to create the report for.
        :param data: The report specification data.
        :param column_id_map: Mapping of column names to their UUIDs in the block model.
        :param fb: Optional feedback interface for progress reporting.
        :param block_model_name: The name of the block model (for display purposes).
        :param preview: Whether to send the ``API-Preview: opt-in`` header with report requests.
            Required when ``data.volume_filter`` is set.
        :param column_unit_map: Mapping of column UUIDs to their unit IDs, used for columns without
            an ``output_unit_id``. If not given, the units are read from the latest block model version.
        :return: A Report instance representing the created report.
        :raises ValueError: If a column isn't in the block model, or a column without an
            ``output_unit_id`` has no unit.
        """

        fb.progress(0.0, "Creating report specification...")
        environment = context.get_environment()
        client = BlockModelAPIClient.from_context(context, preview=preview)
        null_values_policy = (
            _check_null_values_policy(data.null_values_policy) if data.null_values_policy is not None else None
        )

        if column_unit_map is None and any(col_spec.output_unit_id is None for col_spec in data.columns):
            column_unit_map = await _latest_column_units(client, block_model_uuid)

        # Build columns list
        columns = []
        for col_spec in data.columns:
            col_id = column_id_map.get(col_spec.column_name)
            if col_id is None:
                raise ValueError(f"Column '{col_spec.column_name}' not found in block model")
            output_unit_id = col_spec.output_unit_id or (column_unit_map or {}).get(col_id)
            if not output_unit_id:
                raise ValueError(
                    f"Column '{col_spec.column_name}' has no unit. Set the column unit, "
                    "or set output_unit_id on its ReportColumnSpec."
                )
            columns.append(
                ReportColumn(
                    col_id=col_id,
                    label=col_spec._get_label(),
                    aggregation=ReportAggregation(col_spec.aggregation.value),
                    output_unit_id=output_unit_id,
                )
            )

        # Build categories list
        categories = None
        if data.categories:
            categories = []
            for cat_spec in data.categories:
                col_id = column_id_map.get(cat_spec.column_name)
                if col_id is None:
                    raise ValueError(f"Category column '{cat_spec.column_name}' not found in block model")
                categories.append(
                    ReportCategory(
                        col_id=col_id,
                        label=cat_spec._get_label(),
                        values=cat_spec.values,
                    )
                )

        # Build cutoff settings
        cutoff_col_id = None
        if data.cutoff_column_name:
            cutoff_col_id = column_id_map.get(data.cutoff_column_name)
            if cutoff_col_id is None:
                raise ValueError(f"Cut-off column '{data.cutoff_column_name}' not found in block model")

        # Build density settings
        density_col_id = None
        if data.density_column_name:
            density_col_id = column_id_map.get(data.density_column_name)
            if density_col_id is None:
                raise ValueError(f"Density column '{data.density_column_name}' not found in block model")

        volume_filter_options = None
        if data.volume_filter is not None:
            data.volume_filter._check_workspace(environment.workspace_id)
            volume_filter_options = data.volume_filter._to_api()

        # Create the specification
        spec = CreateReportSpecification(
            name=data.name,
            description=data.description,
            columns=columns,
            categories=categories,
            mass_unit_id=data.mass_unit_id,
            density_value=data.density_value,
            density_unit_id=data.density_unit_id,
            density_col_id=density_col_id,
            cutoff_col_id=cutoff_col_id,
            cutoff_values=data.cutoff_values,
            autorun=data.autorun,
        )
        if volume_filter_options is not None:
            spec.volume_filter_options = volume_filter_options
        if null_values_policy is not None:
            spec.null_values_policy = CreateReportNullValuesPolicy(null_values_policy.value)

        fb.progress(0.3, "Submitting to Block Model Service...")

        result = await client._reports_api.create_report_specification(
            workspace_id=str(environment.workspace_id),
            org_id=str(environment.org_id),
            bm_id=str(block_model_uuid),
            create_report_specification=spec,
            run_now=data.run_now,
            additional_headers=client._preview_headers(),
        )

        fb.progress(1.0, "Report specification created")

        return cls(context, block_model_uuid, result, block_model_name=block_model_name, preview=preview)

    async def update(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        autorun: bool | None = None,
        volume_filter: VolumeFilter | None = None,
        null_values_policy: NullValuesPolicy | str | None = None,
        run_now: bool = False,
        fb: IFeedback = NoFeedback,
    ) -> Report:
        """Update this report specification.

        Only the arguments you pass are changed; the rest of the specification is kept.
        Changing the volume filter creates a new revision of the report. To remove the
        volume filter, use `remove_volume_filter()`.

        :param name: New name for the report.
        :param description: New description for the report.
        :param autorun: Whether to run the report automatically when the block model is updated.
        :param volume_filter: New volume filter. Requires this report to have been created or
            listed with ``preview=True``.
        :param null_values_policy: New policy for null values in report columns.
            `NullValuesPolicy.IGNORE_BLOCK` is deprecated and can't be set.
        :param run_now: Whether to run the report immediately after updating it.
        :param fb: Optional feedback interface for progress reporting.
        :return: This report, with the updated specification.

        Example::

            >>> await report.update(
            ...     volume_filter=VolumeFilter.from_object(mesh, relation=SpatialRelation.OUTSIDE),
            ... )
        """
        fb.progress(0.0, "Updating report specification...")

        spec = self._current_update_specification()
        if name is not None:
            spec.name = name
        if description is not None:
            spec.description = description
        if autorun is not None:
            spec.autorun = autorun
        if volume_filter is not None:
            volume_filter._check_workspace(self._context.get_environment().workspace_id)
            spec.volume_filter_options = volume_filter._to_api()
        if null_values_policy is not None:
            spec.null_values_policy = CreateReportNullValuesPolicy(_check_null_values_policy(null_values_policy).value)

        await self._submit_update(spec, run_now)
        fb.progress(1.0, "Report specification updated")
        return self

    async def remove_volume_filter(self, run_now: bool = False, fb: IFeedback = NoFeedback) -> Report:
        """Remove the volume filter from this report, so it reports on all blocks again.

        This creates a new revision of the report. The rest of the specification is kept.

        :param run_now: Whether to run the report immediately after updating it.
        :param fb: Optional feedback interface for progress reporting.
        :return: This report, with the updated specification.
        """
        fb.progress(0.0, "Removing volume filter...")

        spec = self._current_update_specification()
        spec.volume_filter_options = None

        await self._submit_update(spec, run_now)
        fb.progress(1.0, "Volume filter removed")
        return self

    def _current_update_specification(self) -> UpdateReportSpecification:
        # The service replaces the whole specification on update, so start from the current one.
        current = self._specification.model_dump(
            mode="json", include=set(UpdateReportSpecification.model_fields), exclude_unset=True
        )
        return UpdateReportSpecification.model_validate(current)

    async def _submit_update(self, spec: UpdateReportSpecification, run_now: bool) -> None:
        environment = self._context.get_environment()
        client = self._get_client()
        self._specification = await client._reports_api.update_report_specification(
            rs_id=str(self.id),
            workspace_id=str(environment.workspace_id),
            org_id=str(environment.org_id),
            bm_id=str(self._block_model_uuid),
            update_report_specification=spec,
            run_now=run_now,
            additional_headers=client._preview_headers(),
        )

    async def run(
        self,
        version_uuid: UUID | None = None,
        fb: IFeedback = NoFeedback,
        timeout_seconds: float = 120.0,
    ) -> ReportResult:
        """Run the report and wait for the result.

        :param version_uuid: Optional specific version UUID to run the report on.
            If None, runs on the latest version.
        :param fb: Optional feedback interface for progress reporting.
        :param timeout_seconds: Maximum time to wait for the reporting job (default 120 seconds).
        :return: The generated report result.
        :raises TimeoutError: If the reporting job doesn't finish within the timeout.
        :raises JobFailedException: If the reporting job fails.
        """

        fb.progress(0.0, "Running report...")

        client = self._get_client()
        environment = self._context.get_environment()

        # Create job spec
        job_spec = ReportingJobSpec(version_uuid=version_uuid)

        # Run the job
        job_result = await client._reports_api.run_reporting_job(
            rs_id=str(self.id),
            workspace_id=str(environment.workspace_id),
            org_id=str(environment.org_id),
            bm_id=str(self._block_model_uuid),
            reporting_job_spec=job_spec,
            additional_headers=client._preview_headers(),
        )

        fb.progress(0.2, "Waiting for reporting job...")

        try:
            async with asyncio.timeout(timeout_seconds):
                job = await client._poll_job_url(self._block_model_uuid, job_result.job_uuid)
        except TimeoutError:
            raise TimeoutError(
                f"Reporting job {job_result.job_uuid} did not finish within {timeout_seconds} seconds. "
                "It may still be running. refresh() returns the latest available result, "
                "which may belong to an earlier run."
            ) from None
        run_result = extract_payload(job_result.job_uuid, job, ReportRunResult)

        fb.progress(0.8, "Fetching result...")

        # Get the full result
        result = await client._reports_api.get_report_result(
            rs_id=str(self.id),
            report_result_uuid=str(run_result.report_result_uuid),
            workspace_id=str(environment.workspace_id),
            org_id=str(environment.org_id),
            bm_id=str(self._block_model_uuid),
            additional_headers=client._preview_headers(),
        )

        fb.progress(1.0, "Report complete")

        return ReportResult._from_api_result(result)

    async def refresh(
        self,
        fb: IFeedback = NoFeedback,
        timeout_seconds: float = 120.0,
        poll_interval_seconds: float = 2.0,
    ) -> ReportResult:
        """Get the most recent result for this report, waiting if necessary.

        If no results exist yet (e.g., report is still running), this method will
        poll until a result is available or the timeout is reached.

        :param fb: Optional feedback interface for progress reporting.
        :param timeout_seconds: Maximum time to wait for results (default 120 seconds).
        :param poll_interval_seconds: Time between polling attempts (default 2 seconds).
        :return: The latest report result.
        :raises TimeoutError: If no results are available within the timeout period.
        """

        fb.progress(0.0, "Fetching latest result...")

        client = self._get_client()
        environment = self._context.get_environment()

        start_time = time.time()
        attempt = 0

        while True:
            attempt += 1
            elapsed = time.time() - start_time

            # List results (ordered newest first)
            results_list = await client._reports_api.get_report_results_list(
                rs_id=str(self.id),
                workspace_id=str(environment.workspace_id),
                org_id=str(environment.org_id),
                bm_id=str(self._block_model_uuid),
                limit=1,
                additional_headers=client._preview_headers(),
            )

            if results_list.results:
                # Get the full result
                latest = results_list.results[0]
                result = await client._reports_api.get_report_result(
                    rs_id=str(self.id),
                    report_result_uuid=str(latest.report_result_uuid),
                    workspace_id=str(environment.workspace_id),
                    org_id=str(environment.org_id),
                    bm_id=str(self._block_model_uuid),
                    additional_headers=client._preview_headers(),
                )

                fb.progress(1.0, "Result fetched")
                return ReportResult._from_api_result(result)

            # Check timeout
            if elapsed >= timeout_seconds:
                raise TimeoutError(
                    f"No report results available after {timeout_seconds} seconds. "
                    "The report may still be running - try again later."
                )

            # Report progress and wait
            progress = min(0.9, elapsed / timeout_seconds)
            fb.progress(progress, f"Waiting for results (attempt {attempt})...")
            await asyncio.sleep(poll_interval_seconds)

    async def list_results(self, limit: int = 50, fb: IFeedback = NoFeedback) -> list[ReportResult]:
        """List all results for this report.

        :param limit: Maximum number of results to return.
        :param fb: Optional feedback interface for progress reporting.
        :return: List of report results, ordered newest first.
        """
        fb.progress(0.0, "Fetching results...")

        client = self._get_client()
        environment = self._context.get_environment()

        # List results
        results_list = await client._reports_api.get_report_results_list(
            rs_id=str(self.id),
            workspace_id=str(environment.workspace_id),
            org_id=str(environment.org_id),
            bm_id=str(self._block_model_uuid),
            limit=limit,
            additional_headers=client._preview_headers(),
        )

        fb.progress(0.5, f"Fetching {len(results_list.results)} results...")

        # Get full results
        results = []
        for i, summary in enumerate(results_list.results):
            result = await client._reports_api.get_report_result(
                rs_id=str(self.id),
                report_result_uuid=str(summary.report_result_uuid),
                workspace_id=str(environment.workspace_id),
                org_id=str(environment.org_id),
                bm_id=str(self._block_model_uuid),
                additional_headers=client._preview_headers(),
            )
            results.append(ReportResult._from_api_result(result))
            fb.progress(0.5 + 0.5 * (i + 1) / len(results_list.results), f"Fetched {i + 1}/{len(results_list.results)}")

        return results
