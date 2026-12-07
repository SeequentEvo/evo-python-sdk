#  Copyright © 2025 Bentley Systems, Incorporated
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any
from uuid import UUID

from evo import logging
from evo.common import APIConnector, BaseAPIClient, Environment, HealthCheckType, ICache, IContext, ServiceHealth
from evo.common._types import PathLike
from evo.common.data import EmptyResponse, ServiceUser
from evo.common.mcp import mcp_tool
from evo.common.utils import get_service_health

from ._types import Table
from ._utils import convert_dtype, extract_payload
from .data import (
    QUALIFIED_TITLE_SEPARATOR as _QUALIFIED_TITLE_SEPARATOR,
)
from .data import (
    BaseGridDefinition,
    BlockModel,
    ColumnMetadataUpdate,
    FlexibleGridDefinition,
    FullySubBlockedGridDefinition,
    GroupDefinition,
    GroupMetadataUpdate,
    ListingVersion,
    OctreeGridDefinition,
    RegularGridDefinition,
    SubBlockedGridDefinition,
    Version,
)
from .endpoints import models
from .endpoints.api import ColumnOperationsApi, JobsApi, MetadataApi, OperationsApi, ReportsApi, VersionsApi
from .endpoints.models import (
    AnyUrl,
    BBox,
    BBoxXYZ,
    BlockSize,
    ColumnHeaderType,
    CreateData,
    DeltaRequestData,
    GeometryColumns,
    JobErrorPayload,
    JobResponse,
    JobStatus,
    ListingDeltaResponseData,
    Location,
    OctreeSubblocks,
    OutputOptionsParquet,
    QueryCriteria,
    QueryDownload,
    RegularSubblocks,
    Rotation,
    RotationAxis,
    Size3D,
    SizeOptionsFlexible,
    SizeOptionsFullySubBlocked,
    SizeOptionsOctree,
    SizeOptionsRegular,
    UpdateBlockModel,
)
from .exceptions import CacheNotConfiguredException, JobFailedException, MissingColumnInTable
from .io import BlockModelDownload, BlockModelUpload, get_cache_location_for_upload

logger = logging.getLogger("blockmodel.client")

__all__ = [
    "BlockModelAPIClient",
]


def _job_id_from_url(job_url: AnyUrl) -> UUID:
    job_id = job_url.path.split("/")[-1]
    return UUID(job_id)


def _version_from_model(version: models.Version | models.VersionWithChanges) -> Version:
    return Version(
        bm_uuid=version.bm_uuid,
        version_id=version.version_id,
        version_uuid=version.version_uuid,
        created_at=version.created_at,
        created_by=ServiceUser.from_model(version.created_by),
        comment=version.comment,
        bbox=version.bbox,
        base_version_id=version.base_version_id,
        parent_version_id=version.parent_version_id,
        columns=version.mapping.columns,
        groups=version.mapping.groups,
        geoscience_version_id=version.geoscience_version_id,
    )


def _version_listing_from_model(version: models.ListingVersion) -> ListingVersion:
    return ListingVersion(
        bm_uuid=version.bm_uuid,
        version_id=version.version_id,
        version_uuid=version.version_uuid,
        created_at=version.created_at,
        created_by=ServiceUser.from_model(version.created_by),
        comment=version.comment,
        bbox=version.bbox,
        base_version_id=version.base_version_id,
        parent_version_id=version.parent_version_id,
        columns=version.mapping.columns,
        groups=version.mapping.groups,
        geoscience_version_id=version.geoscience_version_id,
    )


_GEOMETRY_COLUMNS = {
    "i",
    "j",
    "k",
    "sidx",
    "start_si",
    "start_sj",
    "start_sk",
    "end_si",
    "end_sj",
    "end_sk",
    "x",
    "y",
    "z",
    "dx",
    "dy",
    "dz",
}


def _group_lite_from_definition(definition: GroupDefinition) -> models.GroupLite:
    """Convert a public :class:`GroupDefinition` to the generated title-addressed ``GroupLite``."""
    return models.GroupLite(**definition.model_dump(exclude_unset=True))


def _group_values_from_update(update: GroupMetadataUpdate) -> models.GroupUpdateMetadataValuesLite:
    """Convert a public :class:`GroupMetadataUpdate` to the generated ``GroupUpdateMetadataValuesLite``.

    Only fields the caller explicitly set are forwarded, so untouched fields are omitted on the wire.
    The public ``new_title`` is mapped onto the wire field ``title`` (a group rename).
    """
    values = update.model_dump(exclude_unset=True)
    if "new_title" in values:
        values["title"] = values.pop("new_title")
    return models.GroupUpdateMetadataValuesLite(**values)


def _build_update_groups_lite(
    new: list[GroupDefinition] | None,
    update: dict[str, GroupMetadataUpdate] | None,
    delete: list[str] | None,
) -> models.UpdateGroupsLite:
    """Build the title-addressed ``UpdateGroupsLite`` payload from the public group arguments."""
    return models.UpdateGroupsLite(
        new=[_group_lite_from_definition(definition) for definition in (new or [])],
        update_metadata=[
            models.GroupUpdateMetadataLite(title=title, values=_group_values_from_update(values))
            for title, values in (update or {}).items()
        ],
        delete=list(delete or []),
    )


def _metadata_values_lite(value: str | None | ColumnMetadataUpdate) -> models.UpdateMetadataValuesLite:
    """Convert a unit ID or :class:`ColumnMetadataUpdate` to the generated ``UpdateMetadataValuesLite``."""
    if isinstance(value, ColumnMetadataUpdate):
        # Only forward fields the caller set, so untouched fields are omitted on the wire.
        return models.UpdateMetadataValuesLite(**value.model_dump(exclude_unset=True))
    return models.UpdateMetadataValuesLite(unit_id=value)


def _upload_title_after_move(current_title: str, update: ColumnMetadataUpdate, separator: str) -> str:
    """Return the data header a re-uploaded column must use once ``update`` has been applied.

    The service expects the uploaded data keyed by the column's post-update qualified title: the leaf title
    (everything after the last ``separator``, which a leaf can never contain) prefixed by the destination group.
    A column whose group is not changing (``group`` omitted or ``None``) keeps its current title; only an
    empty String ``group`` ungroups the column.
    """
    if update.group is None:
        return current_title
    leaf = current_title.rsplit(separator, 1)[-1]
    return f"{update.group}{separator}{leaf}" if update.group else leaf


def _title_from_column_title(column_title: str, group: str | None, separator: str) -> str:
    """Recover a column's plain title from its (possibly qualified) column title.

    ``column_title`` is the column's title in the data table (e.g. ``Assays▸Cu``); ``group`` is the
    qualified group path it should belong to (e.g. ``Assays``). Stripping the ``group`` + ``separator``
    prefix yields the title the service stores. An ungrouped column (no group) keeps its plain title, so
    it is returned as-is.

    :param separator: The qualified-title separator used by the block model (defaults are applied by the
        public methods; internal callers must pass it explicitly).
    """
    if not group:
        return column_title
    prefix = f"{group}{separator}"
    if not column_title.startswith(prefix):
        raise MissingColumnInTable(
            f"column '{column_title}' is declared in group '{group}' but its column title is not the qualified "
            f"title '{prefix}<title>'. Key the data by each column's exact title (see qualify_column_titles)."
        )
    return column_title.removeprefix(prefix)


class BlockModelAPIClient(BaseAPIClient):
    def __init__(
        self,
        environment: Environment,
        connector: APIConnector,
        cache: ICache | None = None,
        preview: bool = False,
    ) -> None:
        """
        Constructor for the Block Model Service client.

        Some methods need a cache to store temporary files. If you want to use these methods, you must provide a cache.

        :param environment: The environment object.
        :param connector: The connector object.
        :param cache: The cache to use for storing temporary files.
        :param preview: Whether to use preview mode and include the ``API-Preview: opt-in`` header.
        """
        super().__init__(environment, connector)
        self._versions_api = VersionsApi(connector)
        self._jobs_api = JobsApi(connector)
        self._operations_api = OperationsApi(connector)
        self._column_operations_api = ColumnOperationsApi(connector)
        self._metadata_api = MetadataApi(connector)
        self._reports_api = ReportsApi(connector)
        self._cache = cache
        self._preview = preview

    @classmethod
    def from_context(cls, context: IContext, preview: bool = False) -> BlockModelAPIClient:
        """Create a BlockModelAPIClient from the given context.

        The context must have a hub_url, org_id, and workspace_id set.

        :param context: The context to create the client from.
        :param preview: Whether to use preview mode and include the ``API-Preview: opt-in`` header.
        :return: A BlockModelAPIClient instance.
        """
        return cls(
            environment=context.get_environment(),
            connector=context.get_connector(),
            cache=context.get_cache(),
            preview=preview,
        )

    def _preview_headers(self) -> dict[str, str]:
        """Return preview opt-in headers for generated endpoint methods."""
        return {"API-Preview": "opt-in"} if self._preview else {}

    async def get_service_health(self, check_type: HealthCheckType = HealthCheckType.FULL) -> ServiceHealth:
        """Get the health of the service.

        :param check_type: The type of health check to perform.

        :return: A ServiceHealth object.

        :raises EvoAPIException: If the API returns an unexpected status code.
        :raises ClientValueError: If the response is not a valid service health check response.
        """
        return await get_service_health(self._connector, "blockmodel", check_type=check_type)

    def _bm_from_model(self, model: models.BlockModel | models.BlockModelAndJobURL) -> BlockModel:
        match model.size_options:
            case SizeOptionsRegular(n_blocks=n_blocks, block_size=block_size):
                grid_definition = RegularGridDefinition(
                    model_origin=[model.model_origin.x, model.model_origin.y, model.model_origin.z],
                    rotations=[(rotation.axis, rotation.angle) for rotation in model.block_rotation],
                    n_blocks=[n_blocks.nx, n_blocks.ny, n_blocks.nz],
                    block_size=[block_size.x, block_size.y, block_size.z],
                )

            case SizeOptionsFullySubBlocked(
                n_parent_blocks=n_parent_blocks, n_subblocks_per_parent=n_subblocks, parent_block_size=parent_block_size
            ):
                grid_definition = FullySubBlockedGridDefinition(
                    model_origin=[model.model_origin.x, model.model_origin.y, model.model_origin.z],
                    rotations=[(rotation.axis, rotation.angle) for rotation in model.block_rotation],
                    n_parent_blocks=[n_parent_blocks.nx, n_parent_blocks.ny, n_parent_blocks.nz],
                    n_subblocks_per_parent=[n_subblocks.nx, n_subblocks.ny, n_subblocks.nz],
                    parent_block_size=[parent_block_size.x, parent_block_size.y, parent_block_size.z],
                )

            case SizeOptionsFlexible(
                n_parent_blocks=n_parent_blocks, n_subblocks_per_parent=n_subblocks, parent_block_size=parent_block_size
            ):
                grid_definition = FlexibleGridDefinition(
                    model_origin=[model.model_origin.x, model.model_origin.y, model.model_origin.z],
                    rotations=[(rotation.axis, rotation.angle) for rotation in model.block_rotation],
                    n_parent_blocks=[n_parent_blocks.nx, n_parent_blocks.ny, n_parent_blocks.nz],
                    n_subblocks_per_parent=[n_subblocks.nx, n_subblocks.ny, n_subblocks.nz],
                    parent_block_size=[parent_block_size.x, parent_block_size.y, parent_block_size.z],
                )

            case SizeOptionsOctree(
                n_parent_blocks=n_parent_blocks, n_subblocks_per_parent=n_subblocks, parent_block_size=parent_block_size
            ):
                grid_definition = OctreeGridDefinition(
                    model_origin=[model.model_origin.x, model.model_origin.y, model.model_origin.z],
                    rotations=[(rotation.axis, rotation.angle) for rotation in model.block_rotation],
                    n_parent_blocks=[n_parent_blocks.nx, n_parent_blocks.ny, n_parent_blocks.nz],
                    n_subblocks_per_parent=[n_subblocks.nx, n_subblocks.ny, n_subblocks.nz],
                    parent_block_size=[parent_block_size.x, parent_block_size.y, parent_block_size.z],
                )

            case _:
                # Fall back to an informative error for unknown types
                raise NotImplementedError(f"Size options type '{type(model.size_options).__name__!r}' is not supported")

        return BlockModel(
            environment=self._environment,
            id=model.bm_uuid,
            name=model.name,
            created_at=model.created_at,
            created_by=ServiceUser.from_model(model.created_by),
            description=model.description,
            grid_definition=grid_definition,
            coordinate_reference_system=model.coordinate_reference_system,
            size_unit_id=model.size_unit_id,
            bbox=model.bbox,
            last_updated_at=model.last_updated_at,
            last_updated_by=ServiceUser.from_model(model.last_updated_by),
            geoscience_object_id=model.geoscience_object_id,
            fill_subblocks=model.fill_subblocks,
        )

    async def _poll_job_url(self, bm_id: UUID, job_id: UUID) -> JobResponse:
        while True:
            response = await self._jobs_api.get_job_status(
                job_id=str(job_id),
                workspace_id=str(self._environment.workspace_id),
                org_id=str(self._environment.org_id),
                bm_id=str(bm_id),
                additional_headers=self._preview_headers(),
            )
            if response.job_status == JobStatus.COMPLETE:
                return response
            elif response.job_status == JobStatus.FAILED:
                payload = extract_payload(job_id, response, JobErrorPayload)
                raise JobFailedException(job_id, payload)
            await asyncio.sleep(1)

    async def _create_block_model(
        self,
        name: str,
        grid_definition: BaseGridDefinition,
        description: str | None = None,
        object_path: str | None = None,
        coordinate_reference_system: str | None = None,
        size_unit_id: str | None = None,
        comment: str | None = None,
        fill_subblocks: bool = False,
    ) -> tuple[models.BlockModelAndJobURL, Version]:
        match grid_definition:
            case RegularGridDefinition(n_blocks=n_blocks, block_size=block_size):
                size_options = SizeOptionsRegular(
                    model_type="regular",
                    n_blocks=Size3D(nx=n_blocks[0], ny=n_blocks[1], nz=n_blocks[2]),
                    block_size=BlockSize(x=block_size[0], y=block_size[1], z=block_size[2]),
                )
            case FullySubBlockedGridDefinition(
                n_parent_blocks=n_parent_blocks, n_subblocks_per_parent=n_subblocks, parent_block_size=parent_block_size
            ):
                size_options = SizeOptionsFullySubBlocked(
                    model_type="fully-sub-blocked",
                    n_parent_blocks=Size3D(nx=n_parent_blocks[0], ny=n_parent_blocks[1], nz=n_parent_blocks[2]),
                    n_subblocks_per_parent=RegularSubblocks(nx=n_subblocks[0], ny=n_subblocks[1], nz=n_subblocks[2]),
                    parent_block_size=BlockSize(x=parent_block_size[0], y=parent_block_size[1], z=parent_block_size[2]),
                )
            case FlexibleGridDefinition(
                n_parent_blocks=n_parent_blocks, n_subblocks_per_parent=n_subblocks, parent_block_size=parent_block_size
            ):
                size_options = SizeOptionsFlexible(
                    model_type="flexible",
                    n_parent_blocks=Size3D(nx=n_parent_blocks[0], ny=n_parent_blocks[1], nz=n_parent_blocks[2]),
                    n_subblocks_per_parent=RegularSubblocks(nx=n_subblocks[0], ny=n_subblocks[1], nz=n_subblocks[2]),
                    parent_block_size=BlockSize(x=parent_block_size[0], y=parent_block_size[1], z=parent_block_size[2]),
                )
            case OctreeGridDefinition(
                n_parent_blocks=n_parent_blocks, n_subblocks_per_parent=n_subblocks, parent_block_size=parent_block_size
            ):
                size_options = SizeOptionsOctree(
                    model_type="variable-octree",
                    n_parent_blocks=Size3D(nx=n_parent_blocks[0], ny=n_parent_blocks[1], nz=n_parent_blocks[2]),
                    n_subblocks_per_parent=OctreeSubblocks(nx=n_subblocks[0], ny=n_subblocks[1], nz=n_subblocks[2]),
                    parent_block_size=BlockSize(x=parent_block_size[0], y=parent_block_size[1], z=parent_block_size[2]),
                )
            case _:
                raise NotImplementedError(f"Unknown grid definition type '{type(grid_definition).__name__}'")
        create_result = await self._operations_api.create_block_model(
            workspace_id=str(self._environment.workspace_id),
            org_id=str(self._environment.org_id),
            create_data=CreateData(
                name=name,
                description=description,
                object_path=object_path,
                coordinate_reference_system=coordinate_reference_system,
                size_unit_id=size_unit_id,
                fill_subblocks=fill_subblocks,
                model_origin=Location(
                    x=grid_definition.model_origin[0],
                    y=grid_definition.model_origin[1],
                    z=grid_definition.model_origin[2],
                ),
                block_rotation=[
                    Rotation(axis=RotationAxis(axis), angle=angle) for axis, angle in grid_definition.rotations
                ],
                size_options=size_options,
                comment=comment,
            ),
            additional_headers=self._preview_headers(),
        )
        job_id = _job_id_from_url(create_result.job_url)
        job_status = await self._poll_job_url(create_result.bm_uuid, job_id)
        version = extract_payload(job_id, job_status, models.Version)
        return create_result, _version_from_model(version)

    async def upload_block_model(
        self,
        bm_id: UUID,
        job_uuid: UUID,
        upload_url: str,
        filename: PathLike,
    ) -> Version:
        """Upload a local file to a block model, notify completion, and poll until the job finishes.

        Uploads the file at the given path to the provided upload URL, notifies the
        block model service that the upload is complete, and then polls the job until
        it finishes processing.

        :param bm_id: The ID of the block model to upload data to.
        :param job_uuid: The UUID of the upload job.
        :param upload_url: The pre-signed URL to upload the file to.
        :param filename: The path to the local file to upload.
        :return: The new version of the block model created from the uploaded data.
        :raises JobFailedException: If the upload processing job fails.
        """

        upload = BlockModelUpload(self._connector, self._environment, bm_id, job_uuid, upload_url)
        await upload.upload_from_path(filename, self._connector.transport)

        # Notify the service that the upload is complete
        await self._column_operations_api.notify_upload_complete(
            org_id=str(self._environment.org_id),
            workspace_id=str(self._environment.workspace_id),
            bm_id=str(bm_id),
            job_id=str(job_uuid),
            additional_headers=self._preview_headers(),
        )

        # Poll until the job completes
        job_status = await self._poll_job_url(bm_id, job_uuid)
        version = extract_payload(job_uuid, job_status, models.Version)
        return _version_from_model(version)

    async def _upload_data(self, bm_id: uuid.UUID, job_id: uuid.UUID, upload_url: str, data: Table) -> Version:
        """Upload data to a block model service, marks the upload as complete and waits for the job to complete."""
        import pyarrow.parquet

        cache_location = get_cache_location_for_upload(self._cache, self._environment, job_id)
        pyarrow.parquet.write_table(data, cache_location)
        return await self.upload_block_model(bm_id, job_id, upload_url, cache_location)

    async def _update_model_no_data(
        self,
        bm_id: UUID,
        columns: models.UpdateColumnsLite,
        comment: str | None = None,
        groups: models.UpdateGroupsLite | None = None,
    ) -> Version:
        """Helper to apply an UpdateColumnsLite and return the resulting Version.
        This is for column operations where new data is not required.
        """
        # Only set ``groups`` when provided so it stays unset (and off the wire) otherwise.
        update_data = models.UpdateDataLite1(columns=columns, comment=comment)
        if groups is not None:
            update_data.groups = groups
        update_response = await self._column_operations_api.update_block_model_from_latest_version(
            org_id=str(self._environment.org_id),
            workspace_id=str(self._environment.workspace_id),
            bm_id=str(bm_id),
            update_data_lite=models.UpdateDataLite(update_data),
            additional_headers=self._preview_headers(),
        )

        job_id = _job_id_from_url(update_response.job_url)
        await self._column_operations_api.notify_upload_complete(
            org_id=str(self._environment.org_id),
            workspace_id=str(self._environment.workspace_id),
            bm_id=str(bm_id),
            job_id=str(job_id),
            additional_headers=self._preview_headers(),
        )
        job_status = await self._poll_job_url(bm_id, job_id)
        version = extract_payload(job_id, job_status, models.Version)
        return _version_from_model(version)

    @mcp_tool(effect="read")
    async def list_block_models(self) -> list[BlockModel]:
        """List block models in the current workspace.

        Returns a list of `BlockModel`s for the workspace referenced by the client's
        `Environment`. Limited to the first 100 results.
        """
        response = await self._metadata_api.list_block_models(
            workspace_id=str(self._environment.workspace_id),
            org_id=str(self._environment.org_id),
            additional_headers=self._preview_headers(),
        )

        return [self._bm_from_model(m) for m in response.results]

    @mcp_tool(effect="read")
    async def get_block_model(self, bm_id: UUID) -> BlockModel:
        """Get a block model by ID.

        :param bm_id: The ID of the block model to retrieve.
        :return: The BlockModel metadata.
        """
        response = await self._metadata_api.retrieve_block_model(
            bm_id=str(bm_id),
            workspace_id=str(self._environment.workspace_id),
            org_id=str(self._environment.org_id),
            additional_headers=self._preview_headers(),
        )
        return self._bm_from_model(response)

    @mcp_tool(effect="read")
    async def list_all_block_models(
        self, page_limit: int | None = 100, deleted: bool | None = None
    ) -> list[BlockModel]:
        """Return all block models for the current workspace, following paginated responses.

        This method will page through the `list_block_models` endpoint using `offset` and `limit`
        until all entries are retrieved. The `page_limit` is clamped to the service maximum (100).

        :param page_limit: Maximum items to request per page (1..100). Defaults to 100.
        :param deleted: (optional)  An optional boolean parameter specifying whether to list only deleted block models.
        :return: A list of `BlockModel` dataclasses for the workspace.
        """
        if page_limit is None:
            page_limit = 100
        if page_limit <= 0:
            raise ValueError("page_limit must be > 0")
        # Service enforces maximum limit of 100
        page_limit = min(page_limit, 100)

        offset = 0
        all_models: list[BlockModel] = []

        while True:
            page = await self._metadata_api.list_block_models(
                workspace_id=str(self._environment.workspace_id),
                org_id=str(self._environment.org_id),
                offset=offset,
                limit=page_limit,
                deleted=deleted,
                additional_headers=self._preview_headers(),
            )

            # Convert and append
            for m in page.results:
                all_models.append(self._bm_from_model(m))

            # Determine stopping condition
            if page.count == 0:
                break
            if page.total is not None:
                if offset + page.count >= page.total:
                    break
            # Advance offset
            offset += page.count

        return all_models

    @mcp_tool(
        effect="read",
        description=(
            "List block model versions in the current workspace, newest first. "
            "Returns at most 100 versions or the service maximum. Column tags are not included."
        ),
    )
    async def list_versions(self, bm_id: UUID) -> list[ListingVersion]:
        """List versions of a block model.

        Returns a list of `ListingVersion`s for the block model referenced by `bm_id`,
        limited to the first 100 results (or the service maximum).

        Versions are ordered from newest to oldest.

        Listing columns never carry ``tags``; fetch a version individually to read tags.

        :param bm_id: The ID of the block model.
        :return: A list of `ListingVersion` dataclasses for the block model, ordered newest to oldest.
        """
        response = await self._versions_api.list_block_model_versions(
            workspace_id=str(self._environment.workspace_id),
            org_id=str(self._environment.org_id),
            bm_id=str(bm_id),
            additional_headers=self._preview_headers(),
        )

        return [_version_listing_from_model(v) for v in response.results]

    @mcp_tool(effect="read")
    async def list_all_versions(self, bm_id: UUID, page_limit: int | None = 100) -> list[ListingVersion]:
        """Return all versions of a block model, following paginated responses.

        This method will page through the `list_block_model_versions` endpoint using `offset` and `limit`
        until all entries are retrieved. The `page_limit` is clamped to the service maximum (100).

        Versions are ordered from newest to oldest.

        Listing columns never carry ``tags``; fetch a version individually to read tags.

        :param bm_id: The ID of the block model.
        :param page_limit: Maximum items to request per page (1..100). Defaults to 100.
        :return: A list of `ListingVersion` dataclasses for the block model, ordered newest to oldest.
        """
        if page_limit is None:
            page_limit = 100
        if page_limit <= 0:
            raise ValueError("page_limit must be > 0")
        # Service enforces maximum limit of 100
        page_limit = min(page_limit, 100)

        offset = 0
        all_versions: list[ListingVersion] = []

        while True:
            page = await self._versions_api.list_block_model_versions(
                workspace_id=str(self._environment.workspace_id),
                org_id=str(self._environment.org_id),
                bm_id=str(bm_id),
                offset=offset,
                limit=page_limit,
                additional_headers=self._preview_headers(),
            )

            # Convert and append
            for v in page.results:
                all_versions.append(_version_listing_from_model(v))

            # Determine stopping condition
            if page.count == 0:
                break
            if page.total is not None:
                if offset + page.count >= page.total:
                    break
            # Advance offset
            offset += page.count

        return all_versions

    @mcp_tool(effect="read")
    async def get_version(self, bm_id: UUID, version_uuid: UUID) -> Version:
        """Get a single version of a block model, including each column's ``tags``.

        Unlike :meth:`list_versions`, which returns ``ListingVersion``s whose columns never carry
        ``tags``, this retrieves a single version whose columns carry their ``tags``.

        :param bm_id: The ID of the block model.
        :param version_uuid: The UUID of the version to retrieve.
        :return: The ``Version``, with columns carrying their ``tags``.
        """
        response = await self._versions_api.retrieve_block_model_version(
            version_id=str(version_uuid),
            workspace_id=str(self._environment.workspace_id),
            org_id=str(self._environment.org_id),
            bm_id=str(bm_id),
            additional_headers=self._preview_headers(),
        )
        return _version_from_model(response)

    async def create_block_model(
        self,
        name: str,
        grid_definition: BaseGridDefinition,
        description: str | None = None,
        object_path: str | None = None,
        coordinate_reference_system: str | None = None,
        size_unit_id: str | None = None,
        initial_data: Table | None = None,
        units: dict[str, str] | None = None,
        tags: dict[str, dict[str, Any]] | None = None,
        comment: str | None = None,
        fill_subblocks: bool = False,
    ) -> tuple[BlockModel, Version]:
        r"""Create a block model.

        Optionally, takes initial data to populate the block model with. Units for the columns within the initial data
        can be provided in the `units` dictionary. This requires the `pyarrow` package to be installed, and the 'cache'
        parameter to be set in the constructor.

        If `initial_data` is provided, this method will wait for the initial data to be successfully uploaded and
        processed before returning. This then returns both the block model and the version created from the initial data
        update.

        Otherwise, if `initial_data` is not provided, this waits for the block model creation job to complete before
        returning. This then returns both the block model and the initial block model version.

        :param name: Name of the block model. This may not contain `/` nor `\`.
        :param grid_definition: Definition of the block model grid.
        :param description: Description of the block model.
        :param object_path: Path of the folder in Geoscience Object Service to create the reference object in.
        :param coordinate_reference_system: Coordinate reference system used in the block model.
        :param size_unit_id: Unit ID denoting the length unit used for the block model's blocks.
        :param initial_data: The initial data to populate the block model with.
        :param units: A dictionary mapping column names within `initial_data` to units.
        :param tags: A dictionary mapping column names within `initial_data` to their tags object. Column tags are a
            preview feature; the client must be constructed with ``preview=True`` to use them.
        :param comment: An optional comment describing the initial data.
        :param fill_subblocks: Sets the default fill_subblocks behaviour for this block model. If ``True``, updates to a
            fully sub-blocked model with ``update_type``=``merge`` and ``geometry_change``=``True`` will fill any missing
            sub-blocks with data from the parent block. Defaults to ``False``.
        :return: A tuple containing the created block model and the version of the block model.

        .. note::
            To place columns in a group, first create the model, define the groups with :meth:`update_groups`,
            then add the columns with ``column_groups`` on :meth:`add_new_columns` /
            :meth:`update_block_model_columns`. Groups cannot be referenced during creation because none exist yet.
        """
        if units is not None and initial_data is None:
            raise ValueError("units can only be provided if initial_data is provided")
        if tags is not None and initial_data is None:
            raise ValueError("tags can only be provided if initial_data is provided")
        if initial_data is not None and self._cache is None:
            raise CacheNotConfiguredException(
                "Cache must be configured to use this method. Please set the 'cache' parameter in the constructor."
            )
        create_result, version = await self._create_block_model(
            name,
            grid_definition,
            description,
            object_path,
            coordinate_reference_system,
            size_unit_id,
            comment,
            fill_subblocks,
        )

        if initial_data is not None:
            if isinstance(grid_definition, SubBlockedGridDefinition):
                geometry_change = True
            else:
                geometry_change = None
            version = await self._add_new_columns(create_result.bm_uuid, initial_data, units, geometry_change, tags)
        return self._bm_from_model(create_result), version

    async def add_new_subblocked_columns(
        self,
        bm_id: UUID,
        data: Table,
        units: dict[str, str] | None = None,
        tags: dict[str, dict[str, Any]] | None = None,
        column_groups: dict[str, str] | None = None,
        separator: str = _QUALIFIED_TITLE_SEPARATOR,
    ) -> Version:
        """Add new columns to an existing sub-blocked block model. This will not change the sub-blocking structure, thus the provided data must match existing sub-blocks in the model.

        Units for the columns can be provided in the `units` dictionary.

        This method requires the `pyarrow` package to be installed, and the 'cache' parameter to be set in the constructor.

        :param bm_id: The ID of the block model to add columns to.
        :param data: The data containing the new columns to add, keyed by each column's title
            (a plain title for an ungrouped column, or the qualified ``group▸title`` for a grouped one).
        :param units: A dictionary mapping column names within `data` to units.
        :param tags: A dictionary mapping column names within `data` to their tags object. Column tags are a preview
            feature; the client must be constructed with ``preview=True`` to use them.
        :param column_groups: A dictionary mapping a grouped column's qualified title (its key in
            `data`, e.g. ``"Assays▸Cu"``) to the qualified title of the group it belongs to (e.g. ``"Assays"``).
            Ungrouped columns are keyed by their plain title in `data` and omitted here. `data` must be keyed by each
            column's exact title; :func:`~evo.blockmodels.data.qualify_column_titles` can build that from
            plain-titled data.
        :param separator: The single character separating a group's qualified title from a column title in
            qualified column titles (e.g. ``Assays▸Cu``). Defaults to ``▸``. Provide this only when the block model
            uses a non-default separator; it is then forwarded to the service for this request.
        :raises CacheNotConfiguredException: If the cache is not configured.
        :return: The new version of the block model with the added columns.
        """
        return await self._add_new_columns(
            bm_id, data, units, geometry_change=False, tags=tags, column_groups=column_groups, separator=separator
        )

    async def _add_new_columns(
        self,
        bm_id: UUID,
        data: Table,
        units: dict[str, str] | None = None,
        geometry_change: bool | None = None,
        tags: dict[str, dict[str, Any]] | None = None,
        column_groups: dict[str, str] | None = None,
        separator: str = _QUALIFIED_TITLE_SEPARATOR,
    ) -> Version:
        """Add new columns to an existing block model.

        For sub-blocked models, this will not change the sub-blocking structure. Thus the block within the data must match existing sub-blocks in the model.

        Units for the columns can be provided in the `units` dictionary.

        This method requires the `pyarrow` package to be installed, and the 'cache' parameter to be set in the constructor.

        :param bm_id: The ID of the block model to add columns to.
        :param data: The data containing the new columns to add, keyed by each column's title
            (a plain title for an ungrouped column, or the qualified ``group▸title`` for a grouped one).
        :param units: A dictionary mapping column names within `data` to units.
        :param geometry_change: Whether the geometry of the block model is changing.
        :param tags: A dictionary mapping column names within `data` to their tags object. Column tags are a preview
            feature; the client must be constructed with ``preview=True`` to use them.
        :param column_groups: A dictionary mapping a grouped column's qualified title (its key in
            `data`, e.g. ``"Assays▸Cu"``) to the qualified title of the group it belongs to (e.g. ``"Assays"``).
            Ungrouped columns are keyed by their plain title in `data` and omitted here. `data` must be keyed by each
            column's exact title; :func:`~evo.blockmodels.data.qualify_column_titles` can build that from
            plain-titled data.
        :param separator: The single character separating a group's qualified title from a column title in
            qualified column titles (e.g. ``Assays▸Cu``). Defaults to ``▸``. Provide this only when the block model
            uses a non-default separator; it is then forwarded to the service for this request.
        :raises CacheNotConfiguredException: If the cache is not configured.
        :return: The new version of the block model with the added columns.
        """
        if self._cache is None:
            raise CacheNotConfiguredException(
                "Cache must be configured to use this method. Please set the 'cache' parameter in the constructor."
            )

        schema = data.schema
        if units is None:
            units = {}
        if tags is None:
            tags = {}
        if column_groups is None:
            column_groups = {}
        new_column_names = {name for name in schema.names if name not in _GEOMETRY_COLUMNS}
        unknown_unit_columns = set(units) - new_column_names
        if unknown_unit_columns:
            raise MissingColumnInTable(f"units reference columns that are not being added: {unknown_unit_columns}")
        unknown_tag_columns = set(tags) - new_column_names
        if unknown_tag_columns:
            raise MissingColumnInTable(f"tags reference columns that are not being added: {unknown_tag_columns}")
        unknown_group_columns = set(column_groups) - new_column_names
        if unknown_group_columns:
            raise MissingColumnInTable(
                f"column_groups reference columns that are not being added: {unknown_group_columns}"
            )
        columns = models.UpdateColumnsLite(
            new=[
                models.ColumnLite(
                    title=_title_from_column_title(name, column_groups.get(name), separator),
                    data_type=convert_dtype(data_type),
                    unit_id=units.get(name),
                    **({"tags": tags[name]} if name in tags else {}),
                    **({"group": column_groups[name]} if name in column_groups else {}),
                )
                for name, data_type in zip(schema.names, schema.types)
                if name not in _GEOMETRY_COLUMNS
            ],
            update=[],
            delete=[],
            rename=[],
        )
        update_response = await self._column_operations_api.update_block_model_from_latest_version(
            org_id=str(self._environment.org_id),
            workspace_id=str(self._environment.workspace_id),
            bm_id=str(bm_id),
            update_data_lite=models.UpdateDataLite(
                models.UpdateDataLite1(
                    columns=columns,
                    update_type=models.UpdateType.replace,
                    geometry_change=geometry_change,
                    **({"qualified_title_separator": separator} if separator != _QUALIFIED_TITLE_SEPARATOR else {}),
                )
            ),
            additional_headers=self._preview_headers(),
        )
        return await self._upload_data(bm_id, update_response.job_uuid, str(update_response.upload_url), data)

    async def add_new_columns(
        self,
        bm_id: UUID,
        data: Table,
        units: dict[str, str] | None = None,
        tags: dict[str, dict[str, Any]] | None = None,
        column_groups: dict[str, str] | None = None,
        separator: str = _QUALIFIED_TITLE_SEPARATOR,
    ) -> Version:
        """Add new columns to an existing regular block model.

        Units for the columns can be provided in the `units` dictionary.

        This method requires the `pyarrow` package to be installed, and the 'cache' parameter to be set in the constructor.

        :param bm_id: The ID of the block model to add columns to.
        :param data: The data containing the new columns to add, keyed by each column's title
            (a plain title for an ungrouped column, or the qualified ``group▸title`` for a grouped one).
        :param units: A dictionary mapping column names within `data` to units.
        :param tags: A dictionary mapping column names within `data` to their tags object. Column tags are a preview
            feature; the client must be constructed with ``preview=True`` to use them.
        :param column_groups: A dictionary mapping a grouped column's qualified title (its key in
            `data`, e.g. ``"Assays▸Cu"``) to the qualified title of the group it belongs to (e.g. ``"Assays"``).
            Ungrouped columns are keyed by their plain title in `data` and omitted here. `data` must be keyed by each
            column's exact title; :func:`~evo.blockmodels.data.qualify_column_titles` can build that from
            plain-titled data.
        :param separator: The single character separating a group's qualified title from a column title in
            qualified column titles (e.g. ``Assays▸Cu``). Defaults to ``▸``. Provide this only when the block model
            uses a non-default separator; it is then forwarded to the service for this request.
        :raises CacheNotConfiguredException: If the cache is not configured.
        :return: The new version of the block model with the added columns.
        """
        return await self._add_new_columns(
            bm_id, data, units, geometry_change=None, tags=tags, column_groups=column_groups, separator=separator
        )

    async def _update_columns(
        self,
        bm_id: UUID,
        data: Table,
        new_columns: list[str],
        update_columns: set[str] | None = None,
        delete_columns: set[str] | None = None,
        units: dict[str, str] | None = None,
        geometry_change: bool | None = None,
        fill_subblocks: bool | None = None,
        tags: dict[str, dict[str, Any]] | None = None,
        column_groups: dict[str, str] | None = None,
        update_type: models.UpdateType = models.UpdateType.replace,
        group_missing_column_override: dict[str, models.MissingColumnPolicy] | None = None,
        separator: str = _QUALIFIED_TITLE_SEPARATOR,
        new_groups: list[GroupDefinition] | None = None,
        column_metadata_updates: dict[str, ColumnMetadataUpdate] | None = None,
    ) -> Version:
        if self._cache is None:
            raise CacheNotConfiguredException(
                "Cache must be configured to use this method. Please set the 'cache' parameter in the constructor."
            )

        schema = data.schema
        if units is None:
            units = {}
        if tags is None:
            tags = {}
        if column_groups is None:
            column_groups = {}
        if column_metadata_updates is None:
            column_metadata_updates = {}
        data_type_map = {name: data_type for name, data_type in zip(schema.names, schema.types)}

        if update_columns is None:
            update_columns = set()

        if delete_columns is None:
            delete_columns = set()

        deleted_and_updated = set(column_metadata_updates) & delete_columns
        if deleted_and_updated:
            raise ValueError(f"Columns {deleted_and_updated} cannot be both deleted and have a metadata update.")

        # New columns are uploaded under their title in ``data``. Existing data updates are uploaded under
        # the title the service will store them under *after* this update: the current title (a qualified
        # ``group▸title`` if grouped, a plain title if not), or the destination title when the same request
        # also moves the column into another group. Data is never renamed, so validate the table directly.
        expected_column_titles = set(new_columns) | {
            _upload_title_after_move(title, column_metadata_updates[title], separator)
            if title in column_metadata_updates
            else title
            for title in update_columns
        }
        missing = expected_column_titles - data_type_map.keys()
        if missing:
            raise MissingColumnInTable(
                f"Columns {missing} are not present in the provided table. Key the data by each column's "
                "exact title (qualified 'group▸title' for grouped columns, plain otherwise)."
            )

        unknown_unit_columns = set(units) - set(new_columns)
        if unknown_unit_columns:
            raise MissingColumnInTable(
                f"units reference columns that are not in new_columns: {unknown_unit_columns}. "
                "To set units on existing columns, use update_column_metadata."
            )

        unknown_tag_columns = set(tags) - set(new_columns)
        if unknown_tag_columns:
            raise MissingColumnInTable(
                f"tags reference columns that are not in new_columns: {unknown_tag_columns}. "
                "To tag existing columns, use update_column_metadata."
            )

        # ``column_groups`` here only assigns *new* columns to a group as they are added. Moving or
        # ungrouping an existing column goes through ``column_metadata_updates``.
        unknown_group_columns = set(column_groups) - set(new_columns)
        if unknown_group_columns:
            raise MissingColumnInTable(
                f"column_groups reference columns that are not in new_columns: {unknown_group_columns}. "
                "column_groups only groups new columns; to move or ungroup an existing column use "
                "column_metadata_updates."
            )

        columns = models.UpdateColumnsLite(
            new=[
                models.ColumnLite(
                    title=_title_from_column_title(new_column, column_groups.get(new_column), separator),
                    data_type=convert_dtype(data_type_map[new_column]),
                    unit_id=units.get(new_column),
                    **({"tags": tags[new_column]} if new_column in tags else {}),
                    **({"group": column_groups[new_column]} if new_column in column_groups else {}),
                )
                for new_column in new_columns
            ],
            update=list(update_columns),
            delete=list(delete_columns),
            rename=[],
            **(
                {
                    "update_metadata": [
                        models.UpdateMetadataLite(title=title, values=_metadata_values_lite(value))
                        for title, value in column_metadata_updates.items()
                    ]
                }
                if column_metadata_updates
                else {}
            ),
        )
        update_response = await self._column_operations_api.update_block_model_from_latest_version(
            org_id=str(self._environment.org_id),
            workspace_id=str(self._environment.workspace_id),
            bm_id=str(bm_id),
            update_data_lite=models.UpdateDataLite(
                models.UpdateDataLite1(
                    columns=columns,
                    update_type=update_type,
                    geometry_change=geometry_change,
                    fill_subblocks=fill_subblocks,
                    **(
                        {"group_missing_column_override": group_missing_column_override}
                        if group_missing_column_override is not None
                        else {}
                    ),
                    **({"groups": _build_update_groups_lite(new_groups, None, None)} if new_groups else {}),
                    **({"qualified_title_separator": separator} if separator != _QUALIFIED_TITLE_SEPARATOR else {}),
                )
            ),
            additional_headers=self._preview_headers(),
        )
        return await self._upload_data(bm_id, update_response.job_uuid, str(update_response.upload_url), data)

    async def update_block_model_columns(
        self,
        bm_id: UUID,
        data: Table,
        new_columns: list[str],
        update_columns: set[str] | None = None,
        delete_columns: set[str] | None = None,
        units: dict[str, str] | None = None,
        tags: dict[str, dict[str, Any]] | None = None,
        update_type: models.UpdateType = models.UpdateType.replace,
        column_groups: dict[str, str] | None = None,
        group_missing_column_override: dict[str, models.MissingColumnPolicy] | None = None,
        separator: str = _QUALIFIED_TITLE_SEPARATOR,
        new_groups: list[GroupDefinition] | None = None,
        column_metadata_updates: dict[str, ColumnMetadataUpdate] | None = None,
    ) -> Version:
        """Add, update, or delete regular block model columns.

        Units for the columns can be provided in the `units` dictionary.

        This method requires the `pyarrow` package to be installed, and the 'cache' parameter to be set in the constructor.

        :param bm_id: The ID of the block model to add columns to.
        :param data: The data containing the affected columns, keyed by each column's title
            (a plain title for an ungrouped column, or the qualified ``group▸title`` for a grouped one).
            :func:`~evo.blockmodels.data.qualify_column_titles` can build these titles from plain-titled data.
        :param new_columns: A list of new columns to add, named by their title in `data` (qualified
            ``group▸title`` for a grouped column, plain otherwise).
        :param update_columns: A set of existing columns to re-upload, each identified by the title the service
            currently stores it under: its qualified title (``group▸title``) if grouped, or its plain title if not.
        :param delete_columns: A set of existing columns to delete, identified the same way as ``update_columns``
            (qualified title if grouped, plain otherwise).
        :param units: A dictionary mapping column names within `data` to units.
        :param tags: A dictionary mapping new column names to their tags object. Column tags are a preview feature; the
            client must be constructed with ``preview=True`` to use them.
        :param column_groups: A dictionary assigning **new** columns to groups: map a new column's qualified
            title (its key in `data`, e.g. ``"Assays▸Cu"``) to the qualified title of the group it belongs to.
            To move or ungroup an *existing* column, use ``column_metadata_updates`` (in the same update) or
            :meth:`update_column_metadata` (on its own).
        :param: update_type: Provide the type of update. Either 'replace' or 'merge' (default: replace)
        :param group_missing_column_override: Per-request override of the resolved missing-column policy for
            specific groups, keyed by the group's **qualified title** (e.g. ``"Assays▸Geochem"``). The override is
            local to this request only and does not affect other groups in the same zone. The service currently
            only supports :attr:`~evo.blockmodels.data.MissingColumnPolicy.USE_PREVIOUS`, which keeps a group's
            omitted columns at their previous values instead of applying the group's resolved policy (e.g.
            ``SET_NULL``).
        :param separator: The single character separating a group's qualified title from a column title in
            qualified column titles (e.g. ``Assays▸Cu``). Defaults to ``▸``. Provide this only when the block model
            uses a non-default separator; it is then forwarded to the service for this request.
        :param new_groups: Definitions of new groups to create in the same update, so a group can be created and
            populated (by new columns or by moving existing ones) atomically in a single new version.
        :param column_metadata_updates: Metadata updates (unit, tags and/or group) for existing columns, applied in
            the same update and keyed by each column's **current** title. Set ``ColumnMetadataUpdate(group=...)`` to
            move a column into a group (or ``""`` to ungroup it). When a moved column's data is re-uploaded (it is in
            ``update_columns``, named by its current title), key that data by its **destination** title, e.g.
            ``Assays▸Cu`` after moving ``Cu`` into ``Assays``. A column cannot also be in ``delete_columns``.
        :raises CacheNotConfiguredException: If the cache is not configured.
        :return: The new version of the block model with the added columns.
        """
        return await self._update_columns(
            bm_id,
            data,
            new_columns,
            update_columns,
            delete_columns,
            units,
            geometry_change=None,
            tags=tags,
            column_groups=column_groups,
            update_type=update_type,
            group_missing_column_override=group_missing_column_override,
            separator=separator,
            new_groups=new_groups,
            column_metadata_updates=column_metadata_updates,
        )

    async def update_subblocked_columns(
        self,
        bm_id: UUID,
        data: Table,
        new_columns: list[str],
        update_columns: set[str] | None = None,
        delete_columns: set[str] | None = None,
        units: dict[str, str] | None = None,
        geometry_change: bool = False,
        fill_subblocks: bool | None = None,
        tags: dict[str, dict[str, Any]] | None = None,
        update_type: models.UpdateType = models.UpdateType.replace,
        column_groups: dict[str, str] | None = None,
        group_missing_column_override: dict[str, models.MissingColumnPolicy] | None = None,
        separator: str = _QUALIFIED_TITLE_SEPARATOR,
        new_groups: list[GroupDefinition] | None = None,
        column_metadata_updates: dict[str, ColumnMetadataUpdate] | None = None,
    ) -> Version:
        """Add, update, or delete sub-blocked block model columns.

        Whether the sub-blocking structure changes can be specified with the `geometry_change` parameter.

        If `True`, the geometry of the sub-blocked model changes, but all existing sub-blocks columns must either be updated or deleted.
        If `False`, the geometry of the sub-blocked model does not change, but the provided data must match existing sub-blocks in the model.

        Units for the columns can be provided in the `units` dictionary.

        This method requires the `pyarrow` package to be installed, and the 'cache' parameter to be set in the constructor.

        :param bm_id: The ID of the block model to add columns to.
        :param data: The data containing the affected columns, keyed by each column's title
            (a plain title for an ungrouped column, or the qualified ``group▸title`` for a grouped one).
            :func:`~evo.blockmodels.data.qualify_column_titles` can build these titles from plain-titled data.
        :param new_columns: A list of new columns to add, named by their title in `data` (qualified
            ``group▸title`` for a grouped column, plain otherwise).
        :param update_columns: A set of existing columns to re-upload, each identified by the title the service
            currently stores it under: its qualified title (``group▸title``) if grouped, or its plain title if not.
        :param delete_columns: A set of existing columns to delete, identified the same way as ``update_columns``
            (qualified title if grouped, plain otherwise).
        :param units: A dictionary mapping column names within `data` to units.
        :param geometry_change: Whether the geometry of the sub-blocked model changes.
        :param fill_subblocks: If ``True``, any missing sub-blocks will be filled with data from the parent block.
            Only applicable for fully sub-blocked models when ``geometry_change`` is ``True``. If ``None`` (the default),
            the block model's own ``fill_subblocks`` setting is used.
        :param tags: A dictionary mapping new column names to their tags object. Column tags are a preview feature; the
            client must be constructed with ``preview=True`` to use them.
        :param column_groups: A dictionary assigning **new** columns to groups: map a new column's qualified
            title (its key in `data`, e.g. ``"Assays▸Cu"``) to the qualified title of the group it belongs to.
            To move or ungroup an *existing* column, use ``column_metadata_updates`` (in the same update) or
            :meth:`update_column_metadata` (on its own).
        :param: update_type: Provide the type of update. Either 'replace' or 'merge' (default: replace)
        :param group_missing_column_override: Per-request override of the resolved missing-column policy for
            specific groups, keyed by the group's **qualified title** (e.g. ``"Assays▸Geochem"``). The override is
            local to this request only and does not affect other groups in the same zone. The service currently
            only supports :attr:`~evo.blockmodels.data.MissingColumnPolicy.USE_PREVIOUS`, which keeps a group's
            omitted columns at their previous values instead of applying the group's resolved policy (e.g.
            ``SET_NULL``).
        :param separator: The single character separating a group's qualified title from a column title in
            qualified column titles (e.g. ``Assays▸Cu``). Defaults to ``▸``. Provide this only when the block model
            uses a non-default separator; it is then forwarded to the service for this request.
        :param new_groups: Definitions of new groups to create in the same update, so a group can be created and
            populated (by new columns or by moving existing ones) atomically in a single new version.
        :param column_metadata_updates: Metadata updates (unit, tags and/or group) for existing columns, applied in
            the same update and keyed by each column's **current** title. Set ``ColumnMetadataUpdate(group=...)`` to
            move a column into a group (or ``""`` to ungroup it). When a moved column's data is re-uploaded (it is in
            ``update_columns``, named by its current title), key that data by its **destination** title, e.g.
            ``Assays▸Cu`` after moving ``Cu`` into ``Assays``. A column cannot also be in ``delete_columns``.
        """
        return await self._update_columns(
            bm_id,
            data,
            new_columns,
            update_columns,
            delete_columns,
            units,
            geometry_change=geometry_change,
            fill_subblocks=fill_subblocks,
            tags=tags,
            column_groups=column_groups,
            update_type=update_type,
            group_missing_column_override=group_missing_column_override,
            separator=separator,
            new_groups=new_groups,
            column_metadata_updates=column_metadata_updates,
        )

    async def update_column_metadata(
        self,
        bm_id: UUID,
        column_updates: dict[str, str | None | ColumnMetadataUpdate],
        comment: str | None = None,
    ) -> Version:
        """Update metadata (e.g., units and tags) for existing block model columns.

        This method updates column properties without requiring data upload or cache configuration.

        Each entry in `column_updates` maps a column title to its update:

        - A ``str`` sets the column's unit ID.
        - ``None`` clears the column's unit ID.
        - A :class:`ColumnMetadataUpdate` sets any combination of unit ID, tags and/or group. Only the
          fields explicitly set on the object are sent; unset fields are left untouched. Set
          ``tags={}`` to clear a column's tags, ``unit_id=None`` to clear its unit, or ``group=""`` to
          move the column out of any group.

        A column's group is metadata, so it can be moved (or ungrouped) here without re-uploading its
        data. Address the column by the title the service currently stores it under: its qualified title
        (``group▸title``) if it is currently grouped, or its plain title if it is not. Set
        ``ColumnMetadataUpdate(group=...)`` to the target group's qualified title (or ``""`` to ungroup).

        Column tags are a preview feature; the client must be constructed with ``preview=True`` to use them.

        :param bm_id: The ID of the block model to update.
        :param column_updates: A dictionary mapping column titles to their metadata update.
                               Example: {"Cu": "%[mass]", "Au": None,
                               "Assays▸Ag": ColumnMetadataUpdate(group="Geology")}
        :param comment: An optional comment describing the metadata changes. This is max 250 characters.
        :return: The new version of the block model with updated metadata.
        """

        update_metadata_list = [
            models.UpdateMetadataLite(title=col_title, values=_metadata_values_lite(value))
            for col_title, value in column_updates.items()
        ]

        columns = models.UpdateColumnsLite(
            new=[],
            update=[],
            delete=[],
            rename=[],
            update_metadata=update_metadata_list,
        )

        return await self._update_model_no_data(bm_id, columns, comment=comment)

    @mcp_tool(effect="destructive")
    async def update_groups(
        self,
        bm_id: UUID,
        *,
        new: list[GroupDefinition] | None = None,
        update: dict[str, GroupMetadataUpdate] | None = None,
        delete: list[str] | None = None,
        move_columns: dict[str, str] | None = None,
        comment: str | None = None,
    ) -> Version:
        """Create, update, and/or delete column groups, and move existing columns between groups.

        This method manages group definitions and group membership without requiring data upload or cache
        configuration. Any combination of ``new``, ``update``, ``delete`` and ``move_columns`` can be supplied
        in a single call, producing a single new version.

        Groups are addressed by their qualified title (a bare title for a top-level group, or segments
        joined by ``▸`` for a nested group). To assign a *new* column to a group, use the ``column_groups``
        parameter on the column methods; to move or ungroup an *existing* column, use ``move_columns``. To resolve a written group back to its server-assigned UUID and
        resolved policy, use the helpers on the returned :class:`~evo.blockmodels.data.Version`, e.g.
        :meth:`~evo.blockmodels.data.Version.group_by_qualified_title`.

        :param bm_id: The ID of the block model to update.
        :param new: Definitions of new groups to create.
        :param update: A dictionary mapping the qualified title of an existing group to the metadata update
            to apply to it. Use :class:`GroupMetadataUpdate` to rename, re-parent, change the missing-column
            policy, replace tags, or toggle the hidden flag.
        :param delete: Qualified titles of groups to delete.
        :param move_columns: A dictionary mapping an existing column's **current** title (qualified
            ``group▸title`` if it is currently grouped, plain otherwise) to the qualified title of the group to
            move it into, or ``""`` to ungroup it. Only the column's group changes; the target group may be one
            created in ``new`` in the same call. To change a column's unit or tags, use
            :meth:`update_column_metadata`.
        :param comment: An optional comment describing the changes. This is max 250 characters.
        :return: The new version of the block model with the updated groups.
        """
        if not new and not update and not delete and not move_columns:
            raise ValueError("At least one of 'new', 'update', 'delete' or 'move_columns' must be provided.")

        columns = models.UpdateColumnsLite(
            new=[],
            update=[],
            delete=[],
            rename=[],
            **(
                {
                    "update_metadata": [
                        models.UpdateMetadataLite(title=title, values=models.UpdateMetadataValuesLite(group=group))
                        for title, group in move_columns.items()
                    ]
                }
                if move_columns
                else {}
            ),
        )
        groups = _build_update_groups_lite(new, update, delete)

        return await self._update_model_no_data(bm_id, columns, comment=comment, groups=groups)

    @mcp_tool(effect="destructive")
    async def rename_block_model_columns(
        self,
        bm_id: UUID,
        column_renames: dict[str, str],
        comment: str | None = None,
    ) -> Version:
        """Rename existing block model columns.

        This method renames columns without requiring data upload or cache configuration.

        :param bm_id: The ID of the block model to update.
        :param column_renames: A dictionary mapping current column titles to their new titles.
                               Example: {"Cu": "Copper", "Au": "Gold"}
        :param comment: An optional comment describing the rename operation. This is max 250 characters.
        :return: The new version of the block model with renamed columns.
        """
        rename_list = [
            models.RenameLite(title=old_title, new_title=new_title) for old_title, new_title in column_renames.items()
        ]

        columns = models.UpdateColumnsLite(
            new=[],
            update=[],
            delete=[],
            rename=rename_list,
        )

        return await self._update_model_no_data(bm_id, columns, comment=comment)

    @mcp_tool(
        effect="destructive",
        description=(
            "Delete existing columns from a block model in the current workspace. "
            "Returns the new version without those columns. No data upload or cache configuration is required."
        ),
    )
    async def delete_block_model_columns(
        self,
        bm_id: UUID,
        column_titles: list[str],
        comment: str | None = None,
    ) -> Version:
        """Delete existing columns from a block model.

        This method deletes columns without requiring data upload or cache configuration.

        :param bm_id: The ID of the block model to update.
        :param column_titles: The titles of the columns to delete.
        :param comment: An optional comment describing the rename operation. This is max 250 characters.
        :return: The new version of the block model with renamed columns.
        """
        columns = models.UpdateColumnsLite(
            new=[],
            update=[],
            delete=column_titles,
            rename=[],
        )

        return await self._update_model_no_data(bm_id, columns, comment=comment)

    async def query_block_model_to_cache(
        self,
        bm_id: UUID,
        columns: list[str | UUID],
        bbox: BBox | BBoxXYZ | None = None,
        version_uuid: UUID | None = None,
        geometry_columns: GeometryColumns = GeometryColumns.coordinates,
        column_headers: ColumnHeaderType = ColumnHeaderType.id,
        exclude_null_rows: bool = True,
        separator: str = _QUALIFIED_TITLE_SEPARATOR,
    ) -> Path:
        """Query a block model and download the result as a Parquet file to the cache.

        This requires the 'cache' parameter to be set in the constructor.

        :param bm_id: The ID of the block model to query.
        :param columns: The columns to query, can either be the title or the ID of the column.
        :param bbox: The bounding box to query, if None (the default) the entire block model is queried.
        :param version_uuid: The version UUID to query, if None (the default) the latest version is queried.
        :param geometry_columns: Whether rows in the returned table should include coordinates, or block indices of the
            block, that the row belongs to.
        :param column_headers: Whether the names of the columns in the returned column should be the title or the ID of
            the block model column.
        :param exclude_null_rows: Whether to exclude rows where all values are null within the queried columns.
        :param separator: The single character separating a group's qualified title from a column title in qualified
            column titles (e.g. ``Assays▸Cu``). Defaults to ``▸``. Provide this only when the block model uses a
            non-default separator; it is then used to parse any qualified titles in ``columns`` and to render returned
            qualified headers, and is forwarded to the service for this request. It must match the separator the model
            was written with, otherwise the query is rejected.
        :return: The file path of the downloaded Parquet file in the cache.
        :raises CacheNotConfiguredException: If the cache is not configured.
        :raises JobFailedException: If the job failed.
        """
        if self._cache is None:
            raise CacheNotConfiguredException(
                "Cache must be configured to use this method. Please set the 'cache' parameter in the constructor."
            )

        query_result = await self._versions_api.query_block_model_latest_as_post(
            bm_id=str(bm_id),
            workspace_id=str(self._environment.workspace_id),
            org_id=str(self._environment.org_id),
            query_criteria=QueryCriteria(
                columns=[str(c) for c in columns],  # Convert any UUIDs to strings
                bbox=bbox,
                version_uuid=version_uuid,
                geometry_columns=geometry_columns,
                output_options=OutputOptionsParquet(
                    file_format="parquet",
                    column_headers=column_headers,
                    exclude_null_rows=exclude_null_rows,
                ),
                **({"qualified_title_separator": separator} if separator != _QUALIFIED_TITLE_SEPARATOR else {}),
            ),
            additional_headers=self._preview_headers(),
        )

        # Poll the job URL until it is complete
        job_id = _job_id_from_url(query_result.job_url)
        job = await self._poll_job_url(bm_id, job_id)
        payload = extract_payload(job_id, job, QueryDownload)

        # Download the result to a file in the cache
        download = BlockModelDownload(
            self._connector, self._environment, query_result, job_id, str(payload.download_url)
        )
        return await download.download_to_cache(self._cache, self._connector.transport)

    async def query_block_model_as_table(
        self,
        bm_id: UUID,
        columns: list[str | UUID],
        bbox: BBox | BBoxXYZ | None = None,
        version_uuid: UUID | None = None,
        geometry_columns: GeometryColumns = GeometryColumns.coordinates,
        column_headers: ColumnHeaderType = ColumnHeaderType.id,
        exclude_null_rows: bool = True,
        separator: str = _QUALIFIED_TITLE_SEPARATOR,
    ) -> Table:
        """Query a block model and return the result as a PyArrow Table.

        This requires the `pyarrow` package to be installed, and the 'cache' parameter to be set in the constructor.

        :param bm_id: The ID of the block model to query.
        :param columns: The columns to query, can either be the title or the ID of the column.
        :param bbox: The bounding box to query, if None (the default) the entire block model is queried.
        :param version_uuid: The version UUID to query, if None (the default) the latest version is queried.
        :param geometry_columns: Whether rows in the returned table should include coordinates, or block indices of the
            block, that the row belongs to.
        :param column_headers: Whether the names of the columns in the returned column should be the title or the ID of
            the block model column.
        :param exclude_null_rows: Whether to exclude rows where all values are null within the queried columns.
        :param separator: The single character separating a group's qualified title from a column title in qualified
            column titles (e.g. ``Assays▸Cu``). Defaults to ``▸``. Provide this only when the block model uses a
            non-default separator; it is then used to parse any qualified titles in ``columns`` and to render returned
            qualified headers, and is forwarded to the service for this request. It must match the separator the model
            was written with, otherwise the query is rejected.
        :return: The result as a PyArrow Table.
        :raises CacheNotConfiguredException: If the cache is not configured.
        :raises JobFailedException: If the job failed.
        """
        import pyarrow.parquet

        path = await self.query_block_model_to_cache(
            bm_id=bm_id,
            columns=columns,
            bbox=bbox,
            version_uuid=version_uuid,
            geometry_columns=geometry_columns,
            column_headers=column_headers,
            exclude_null_rows=exclude_null_rows,
            separator=separator,
        )
        return pyarrow.parquet.read_table(path)

    async def get_deltas_for_block_model(
        self,
        version_id: UUID,
        bm_id: UUID,
        delta_request_data: DeltaRequestData,
    ) -> ListingDeltaResponseData | EmptyResponse:
        """Check for changes to a block model between two versions within a bounding box.

        Delegates to the versions API ``get_deltas_for_block_model`` endpoint. Changes
        include additions, deletions, and updates to the specified columns within the
        provided bounding box.

        :param version_id: The starting version UUID (changes are searched *after* this version).
        :param bm_id: The ID of the block model.
        :param delta_request_data: The delta request payload specifying columns, bounding box, and options.
        :return: A ``ListingDeltaResponseData`` describing any detected changes, or an ``EmptyResponse`` (HTTP 304)
            when no changes are found.
        """
        return await self._versions_api.get_deltas_for_block_model(
            str(version_id),
            str(self._environment.workspace_id),
            str(self._environment.org_id),
            str(bm_id),
            delta_request_data,
            additional_headers=self._preview_headers(),
        )

    @mcp_tool(effect="destructive")
    async def update_block_model_metadata(
        self,
        bm_id: UUID,
        update_block_model: UpdateBlockModel,
    ) -> BlockModel:
        """Update a block model's metadata.

        Updates the block model name, description, coordinate reference system,
        size unit ID, and/or fill sub-blocks setting for the given block model.

        :param bm_id: The ID of the block model to update.
        :param update_block_model: The update payload containing the fields to change.
        :return: The updated BlockModel.
        """
        response = await self._operations_api.update_block_model(
            workspace_id=str(self._environment.workspace_id),
            org_id=str(self._environment.org_id),
            bm_id=str(bm_id),
            update_block_model=update_block_model,
            additional_headers=self._preview_headers(),
        )
        return self._bm_from_model(response)

    async def delete_block_model(self, bm_id: UUID) -> EmptyResponse:
        """Delete a block model from the current workspace.

        :param bm_id: The ID of the block model to delete.
        :return: An empty response on success.
        """
        return await self._operations_api.delete_block_model(
            bm_id=str(bm_id),
            workspace_id=str(self._environment.workspace_id),
            org_id=str(self._environment.org_id),
            additional_headers=self._preview_headers(),
        )
