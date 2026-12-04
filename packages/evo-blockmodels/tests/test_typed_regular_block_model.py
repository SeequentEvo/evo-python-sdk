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
import uuid
from datetime import datetime, timezone
from typing import Iterable
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow
import pytest

from evo.blockmodels import BlockModelAPIClient
from evo.blockmodels.client import _version_from_model
from evo.blockmodels.endpoints import models
from evo.blockmodels.endpoints.models import JobResponse, JobStatus, RotationAxis
from evo.blockmodels.typed import Point3, RegularBlockModel, RegularBlockModelData, Size3d, Size3i
from evo.common import ServiceUser, StaticContext
from evo.common.data import HTTPHeaderDict, RequestMethod
from evo.common.test_tools import BASE_URL, MockResponse, TestWithConnector, TestWithStorage
from evo.common.utils import get_header_metadata
from utils import JobPollingRequestHandler

BM_UUID = uuid.uuid4()
GOOSE_UUID = uuid.uuid4()
GOOSE_VERSION_ID = "2"
DATE = datetime(2021, 1, 1, tzinfo=timezone.utc)
MODEL_USER = models.IMSUserInfo(email="test@test.com", name="Test User", id=uuid.uuid4())
USER = ServiceUser.from_model(MODEL_USER)
BM_BBOX = models.BBoxXYZ(
    x_minmax=models.FloatRange(min=0, max=10),
    y_minmax=models.FloatRange(min=0, max=10),
    z_minmax=models.FloatRange(min=0, max=10),
)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("origin", Point3(float("nan"), 2, 3)),
        ("n_blocks", Size3i(0, 5, 6)),
        ("block_size", Size3d(0, 1, 2)),
    ],
)
def test_regular_block_model_data_rejects_invalid_named_geometry(field, value):
    kwargs = {"name": "Test", "origin": Point3(1, 2, 3), "n_blocks": Size3i(4, 5, 6), "block_size": Size3d(1, 1, 1)}
    kwargs[field] = value
    with pytest.raises(ValueError, match="value must contain three"):
        RegularBlockModelData(**kwargs)


@pytest.mark.parametrize(
    ("origin", "n_blocks", "block_size"),
    [
        ([1, 2, 3], [4, 5, 6], [0.5, 1.5, 2.5]),
        ((1, 2, 3), (4, 5, 6), (0.5, 1.5, 2.5)),
        (np.array([1, 2, 3]), np.array([4, 5, 6]), np.array([0.5, 1.5, 2.5])),
        (Point3(1, 2, 3), Size3i(4, 5, 6), Size3d(0.5, 1.5, 2.5)),
    ],
)
def test_regular_block_model_data_normalizes_geometry(origin, n_blocks, block_size):
    data = RegularBlockModelData(name="Test", origin=origin, n_blocks=n_blocks, block_size=block_size)
    assert data.name == "Test"
    assert type(data.origin) is Point3
    assert type(data.n_blocks) is Size3i
    assert type(data.block_size) is Size3d
    assert data.origin == Point3(1, 2, 3)
    assert data.n_blocks == Size3i(4, 5, 6)
    assert data.block_size == Size3d(0.5, 1.5, 2.5)


def test_regular_block_model_data_requires_keyword_arguments():
    with pytest.raises(TypeError):
        RegularBlockModelData("Test", (1, 2, 3), (4, 5, 6), (1, 1, 1))
    with pytest.raises(TypeError):
        RegularBlockModelData(origin=(1, 2, 3), n_blocks=(4, 5, 6), block_size=(1, 1, 1))


def test_regular_block_model_data_defaults_are_independent():
    first = RegularBlockModelData(name="First", origin=(1, 2, 3), n_blocks=(4, 5, 6), block_size=(1, 1, 1))
    second = RegularBlockModelData(name="Second", origin=(1, 2, 3), n_blocks=(4, 5, 6), block_size=(1, 1, 1))

    first.rotations.append((RotationAxis.x, 20))
    first.units["grade"] = "g/t"

    assert second.rotations == []
    assert second.units == {}


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("origin", [1, 2], ValueError),
        ("origin", np.array([[1, 2, 3]]), ValueError),
        ("origin", [[1], 2, 3], ValueError),
        ("origin", [float("nan"), 2, 3], ValueError),
        ("origin", "1,2,3", TypeError),
        ("n_blocks", (1, 2), ValueError),
        ("n_blocks", np.array([1, 2.5, 3]), ValueError),
        ("n_blocks", [1, 0, 3], ValueError),
        ("n_blocks", [1, 2.5, 3], ValueError),
        ("n_blocks", [1, True, 3], ValueError),
        ("block_size", [1, 2, 3, 4], ValueError),
        ("block_size", np.array([1, float("inf"), 3]), ValueError),
        ("block_size", [1, -2, 3], ValueError),
        ("block_size", [1, float("inf"), 3], ValueError),
    ],
)
def test_regular_block_model_data_rejects_invalid_geometry(field, value, error):
    kwargs = {"name": "Test", "origin": [1, 2, 3], "n_blocks": [4, 5, 6], "block_size": [1, 2, 3]}
    kwargs[field] = value
    with pytest.raises(error, match="value must"):
        RegularBlockModelData(**kwargs)


def _mock_create_result(environment) -> models.BlockModelAndJobURL:
    return models.BlockModelAndJobURL(
        bbox=BM_BBOX,
        block_rotation=[models.Rotation(axis=RotationAxis.x, angle=20)],
        bm_uuid=BM_UUID,
        name="Test BM",
        description="Test Block Model",
        coordinate_reference_system="EPSG:4326",
        size_unit_id="m",
        workspace_id=environment.workspace_id,
        org_uuid=environment.org_id,
        model_origin=models.Location(x=0, y=0, z=0),
        normalized_rotation=[0, 20, 0],
        size_options=models.SizeOptionsRegular(
            model_type="regular",
            n_blocks=models.Size3D(nx=10, ny=10, nz=10),
            block_size=models.BlockSize(x=1, y=1, z=1),
        ),
        geoscience_object_id=GOOSE_UUID,
        created_at=DATE,
        created_by=MODEL_USER,
        last_updated_at=DATE,
        last_updated_by=MODEL_USER,
        job_url=f"{BASE_URL}/jobs/{uuid.uuid4()}",
    )


def _mock_block_model(environment) -> models.BlockModel:
    return models.BlockModel(
        bbox=BM_BBOX,
        block_rotation=[models.Rotation(axis=RotationAxis.x, angle=20)],
        bm_uuid=BM_UUID,
        name="Test BM",
        description="Test Block Model",
        coordinate_reference_system="EPSG:4326",
        size_unit_id="m",
        workspace_id=environment.workspace_id,
        org_uuid=environment.org_id,
        model_origin=models.Location(x=0, y=0, z=0),
        normalized_rotation=[0, 20, 0],
        size_options=models.SizeOptionsRegular(
            model_type="regular",
            n_blocks=models.Size3D(nx=10, ny=10, nz=10),
            block_size=models.BlockSize(x=1, y=1, z=1),
        ),
        geoscience_object_id=GOOSE_UUID,
        created_at=DATE,
        created_by=MODEL_USER,
        last_updated_at=DATE,
        last_updated_by=MODEL_USER,
    )


def _mock_version(
    version_id: int, version_uuid: uuid.UUID, goose_version_id: str, bbox=None, columns: Iterable[models.Column] = ()
) -> models.Version:
    return models.Version(
        base_version_id=None if version_id == 1 else version_id - 1,
        bbox=bbox,
        bm_uuid=BM_UUID,
        comment="",
        created_at=DATE,
        created_by=MODEL_USER,
        geoscience_version_id=goose_version_id,
        mapping=models.Mapping(columns=list(columns)),
        parent_version_id=version_id - 1,
        version_id=version_id,
        version_uuid=version_uuid,
    )


FIRST_VERSION = _mock_version(1, uuid.uuid4(), "2")

UPDATE_RESULT = models.UpdateWithUrl(
    changes=models.UpdateDataLite(
        models.UpdateDataLite1(columns=models.UpdateColumnsLite(new=[], update=[], rename=[], delete=[]))
    ),
    version_uuid=FIRST_VERSION.version_uuid,
    job_uuid=uuid.uuid4(),
    job_url=f"{BASE_URL}/jobs/{uuid.uuid4()}",
    upload_url=f"{BASE_URL}/upload/{uuid.uuid4()}",
)

SECOND_VERSION = _mock_version(
    2,
    uuid.uuid4(),
    "3",
    models.BBox(
        i_minmax=models.IntRange(min=1, max=3),
        j_minmax=models.IntRange(min=4, max=6),
        k_minmax=models.IntRange(min=7, max=9),
    ),
    columns=[
        models.Column(col_id=str(uuid.uuid4()), title="col1", data_type=models.DataType.Utf8),
        models.Column(col_id=str(uuid.uuid4()), title="col2", data_type=models.DataType.Float64),
    ],
)


class CreateTypedBlockModelRequestHandler(JobPollingRequestHandler):
    def __init__(
        self,
        create_result: models.BlockModelAndJobURL,
        job_response: JobResponse,
        update_result: models.UpdateWithUrl | None = None,
        update_job_response: JobResponse | None = None,
        pending_request: int = 0,
    ) -> None:
        super().__init__(job_response, pending_request)
        self._create_result = create_result
        self._update_result = update_result
        self._update_job_response = update_job_response

    async def request(
        self,
        method: RequestMethod,
        url: str,
        headers: HTTPHeaderDict | None = None,
        post_params: list[tuple[str, str | bytes]] | None = None,
        body: object | str | bytes | None = None,
        request_timeout: int | float | tuple[int | float, int | float] | None = None,
    ) -> MockResponse:
        match method:
            case RequestMethod.POST if url.endswith("/block-models"):
                return MockResponse(status_code=201, content=self._create_result.model_dump_json())
            case RequestMethod.POST if url.endswith("/uploaded"):
                job_url, _ = url.rsplit("/", 1)
                return MockResponse(status_code=201, content=json.dumps({"job_url": job_url}))
            case RequestMethod.PATCH:
                if self._update_result is None:
                    return self.not_found()
                self._job_response = self._update_job_response
                return MockResponse(status_code=202, content=self._update_result.model_dump_json())
            case RequestMethod.GET:
                return self.job_poll()
            case _:
                return self.not_found()


class UpdateTypedBlockModelRequestHandler(JobPollingRequestHandler):
    def __init__(
        self,
        update_result: models.UpdateWithUrl,
        job_response: JobResponse,
        pending_request: int = 0,
    ) -> None:
        super().__init__(job_response, pending_request)
        self._update_result = update_result

    async def request(
        self,
        method: RequestMethod,
        url: str,
        headers: HTTPHeaderDict | None = None,
        post_params: list[tuple[str, str | bytes]] | None = None,
        body: object | str | bytes | None = None,
        request_timeout: int | float | tuple[int | float, int | float] | None = None,
    ) -> MockResponse:
        match method:
            case RequestMethod.POST if url.endswith("/uploaded"):
                job_url, _ = url.rsplit("/", 1)
                return MockResponse(status_code=201, content=json.dumps({"job_url": job_url}))
            case RequestMethod.PATCH:
                return MockResponse(status_code=202, content=self._update_result.model_dump_json())
            case RequestMethod.GET:
                return self.job_poll()
            case _:
                return self.not_found()


class TestRegularBlockModelCreate(TestWithConnector, TestWithStorage):
    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    @property
    def base_path(self) -> str:
        return f"blockmodel/orgs/{self.environment.org_id}/workspaces/{self.environment.workspace_id}"

    async def test_create_without_data(self) -> None:
        """Test creating a block model without initial data."""
        self.transport.set_request_handler(
            CreateTypedBlockModelRequestHandler(
                create_result=_mock_create_result(self.environment),
                job_response=JobResponse(
                    job_status=JobStatus.COMPLETE,
                    payload=FIRST_VERSION,
                ),
            )
        )

        data = RegularBlockModelData(
            name="Test BM",
            description="Test Block Model",
            origin=Point3(0, 0, 0),
            n_blocks=Size3i(10, 10, 10),
            block_size=Size3d(1.0, 1.0, 1.0),
            rotations=[(RotationAxis.x, 20)],
            coordinate_reference_system="EPSG:4326",
            size_unit_id="m",
        )

        block_model = await RegularBlockModel.create(self.context, data, path="test/path")

        self.assertEqual(block_model.id, BM_UUID)
        self.assertEqual(block_model.name, "Test BM")
        self.assertEqual(block_model.description, "Test Block Model")
        self.assertEqual(block_model.origin, Point3(0, 0, 0))
        self.assertEqual(block_model.n_blocks, Size3i(10, 10, 10))
        self.assertEqual(block_model.block_size, Size3d(1.0, 1.0, 1.0))
        self.assertEqual(block_model.rotations, [(RotationAxis.x, 20)])
        self.assertTrue(block_model.cell_data.empty)

    async def test_create_with_data(self) -> None:
        """Test creating a block model with initial cell data."""
        self.transport.set_request_handler(
            CreateTypedBlockModelRequestHandler(
                create_result=_mock_create_result(self.environment),
                job_response=JobResponse(
                    job_status=JobStatus.COMPLETE,
                    payload=FIRST_VERSION,
                ),
                update_result=UPDATE_RESULT,
                update_job_response=JobResponse(
                    job_status=JobStatus.COMPLETE,
                    payload=SECOND_VERSION,
                ),
            )
        )

        cell_data = pd.DataFrame(
            {
                "i": [1, 2, 3],
                "j": [4, 5, 6],
                "k": [7, 8, 9],
                "col1": ["A", "B", "B"],
                "col2": [4.5, 5.3, 6.2],
            }
        )

        data = RegularBlockModelData(
            name="Test BM",
            description="Test Block Model",
            origin=Point3(0, 0, 0),
            n_blocks=Size3i(10, 10, 10),
            block_size=Size3d(1.0, 1.0, 1.0),
            rotations=[(RotationAxis.x, 20)],
            coordinate_reference_system="EPSG:4326",
            size_unit_id="m",
            cell_data=cell_data,
            units={"col2": "g/t"},
        )

        with mock.patch("evo.common.io.upload.StorageDestination") as mock_destination:
            mock_destination.upload_file = mock.AsyncMock()
            block_model = await RegularBlockModel.create(self.context, data, path="test/path")
            mock_destination.upload_file.assert_called_once()

        self.assertEqual(block_model.id, BM_UUID)
        self.assertEqual(block_model.name, "Test BM")
        self.assertEqual(block_model.version.version_id, 2)
        self.assertEqual(len(block_model.cell_data), 3)
        self.assertIn("col1", block_model.cell_data.columns)
        self.assertIn("col2", block_model.cell_data.columns)


class TestRegularBlockModelGet(TestWithConnector, TestWithStorage):
    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    async def test_get_block_model(self) -> None:
        """Test retrieving an existing block model."""
        from evo.blockmodels.data import BlockModel as BlockModelData
        from evo.blockmodels.data import RegularGridDefinition

        test_df = pd.DataFrame(
            {
                "x": [0.5, 1.5, 2.5],
                "y": [0.5, 1.5, 2.5],
                "z": [0.5, 1.5, 2.5],
                "col1": ["A", "B", "C"],
            }
        )
        test_table = pyarrow.Table.from_pandas(test_df)

        with (
            mock.patch.object(BlockModelAPIClient, "get_block_model") as mock_get_bm,
            mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query,
            mock.patch.object(BlockModelAPIClient, "list_versions") as mock_list_versions,
            mock.patch.object(BlockModelAPIClient, "get_version") as mock_get_version,
        ):
            # Setup mock return values
            mock_metadata = BlockModelData(
                environment=self.environment,
                id=BM_UUID,
                name="Test BM",
                description="Test Block Model",
                created_at=DATE,
                created_by=USER,
                grid_definition=RegularGridDefinition(
                    model_origin=[0, 0, 0],
                    rotations=[(RotationAxis.x, 20)],
                    n_blocks=[10, 10, 10],
                    block_size=[1.0, 1.0, 1.0],
                ),
                coordinate_reference_system="EPSG:4326",
                size_unit_id="m",
                bbox=BM_BBOX,
                last_updated_at=DATE,
                last_updated_by=USER,
                geoscience_object_id=GOOSE_UUID,
            )
            mock_get_bm.return_value = mock_metadata
            mock_query.return_value = test_table
            mock_list_versions.return_value = [
                self._create_version(1, FIRST_VERSION.version_uuid),
            ]
            mock_get_version.return_value = self._create_version(1, FIRST_VERSION.version_uuid)

            block_model = await RegularBlockModel.get(self.context, BM_UUID)

        self.assertEqual(block_model.id, BM_UUID)
        self.assertEqual(block_model.name, "Test BM")
        self.assertEqual(block_model.origin, Point3(0, 0, 0))
        self.assertEqual(block_model.n_blocks, Size3i(10, 10, 10))
        self.assertEqual(block_model.block_size, Size3d(1.0, 1.0, 1.0))
        self.assertEqual(len(block_model.cell_data), 3)

    def _create_version(self, version_id: int, version_uuid: uuid.UUID):
        """Helper to create a Version object for testing."""
        from evo.blockmodels.data import Version

        return Version(
            bm_uuid=BM_UUID,
            version_id=version_id,
            version_uuid=version_uuid,
            created_at=DATE,
            created_by=USER,
            comment="",
            bbox=None,
            base_version_id=None if version_id == 1 else version_id - 1,
            parent_version_id=version_id - 1,
            columns=[],
            groups=[],
            geoscience_version_id=str(version_id + 1),
        )

    async def test_get_block_model_with_version(self) -> None:
        """Test retrieving a specific version of a block model."""
        from evo.blockmodels.data import BlockModel as BlockModelData
        from evo.blockmodels.data import RegularGridDefinition

        version_uuid = uuid.uuid4()

        test_df = pd.DataFrame(
            {
                "x": [0.5, 1.5, 2.5],
                "y": [0.5, 1.5, 2.5],
                "z": [0.5, 1.5, 2.5],
                "col1": ["A", "B", "C"],
            }
        )
        test_table = pyarrow.Table.from_pandas(test_df)

        with (
            mock.patch.object(BlockModelAPIClient, "get_block_model") as mock_get_bm,
            mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query,
            mock.patch.object(BlockModelAPIClient, "list_versions") as mock_list_versions,
            mock.patch.object(BlockModelAPIClient, "get_version") as mock_get_version,
        ):
            mock_metadata = BlockModelData(
                environment=self.environment,
                id=BM_UUID,
                name="Test BM",
                description="Test Block Model",
                created_at=DATE,
                created_by=USER,
                grid_definition=RegularGridDefinition(
                    model_origin=[0, 0, 0],
                    rotations=[(RotationAxis.x, 20)],
                    n_blocks=[10, 10, 10],
                    block_size=[1.0, 1.0, 1.0],
                ),
                coordinate_reference_system="EPSG:4326",
                size_unit_id="m",
                bbox=BM_BBOX,
                last_updated_at=DATE,
                last_updated_by=USER,
                geoscience_object_id=GOOSE_UUID,
            )
            mock_get_bm.return_value = mock_metadata
            mock_query.return_value = test_table
            mock_list_versions.return_value = [
                self._create_version(2, version_uuid),
                self._create_version(1, FIRST_VERSION.version_uuid),
            ]
            mock_get_version.return_value = self._create_version(2, version_uuid)

            block_model = await RegularBlockModel.get(self.context, BM_UUID, version_id=version_uuid)

        self.assertEqual(block_model.id, BM_UUID)
        self.assertEqual(block_model.version.version_uuid, version_uuid)


class TestRegularBlockModelUpdateAttributes(TestWithConnector, TestWithStorage):
    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    async def test_update_attributes(self) -> None:
        """Test updating attributes on an existing block model."""
        self.transport.set_request_handler(
            UpdateTypedBlockModelRequestHandler(
                update_result=UPDATE_RESULT,
                job_response=JobResponse(
                    job_status=JobStatus.COMPLETE,
                    payload=SECOND_VERSION,
                ),
            )
        )

        # Create a mock RegularBlockModel instance
        from evo.blockmodels.data import BlockModel as BlockModelData
        from evo.blockmodels.data import RegularGridDefinition, Version

        client = BlockModelAPIClient.from_context(self.context)
        metadata = BlockModelData(
            environment=self.environment,
            id=BM_UUID,
            name="Test BM",
            description="Test Block Model",
            created_at=DATE,
            created_by=USER,
            grid_definition=RegularGridDefinition(
                model_origin=[0, 0, 0],
                rotations=[(RotationAxis.x, 20)],
                n_blocks=[10, 10, 10],
                block_size=[1.0, 1.0, 1.0],
            ),
            coordinate_reference_system="EPSG:4326",
            size_unit_id="m",
            bbox=BM_BBOX,
            last_updated_at=DATE,
            last_updated_by=USER,
            geoscience_object_id=GOOSE_UUID,
        )
        version = Version(
            bm_uuid=BM_UUID,
            version_id=1,
            version_uuid=FIRST_VERSION.version_uuid,
            created_at=DATE,
            created_by=USER,
            comment="",
            bbox=None,
            base_version_id=None,
            parent_version_id=0,
            columns=[],
            groups=[],
            geoscience_version_id="2",
        )
        cell_data = pd.DataFrame(
            {
                "i": [1, 2, 3],
                "j": [4, 5, 6],
                "k": [7, 8, 9],
            }
        )

        block_model = RegularBlockModel(
            client=client,
            metadata=metadata,
            version=version,
            cell_data=cell_data,
        )

        # Update with new columns
        new_data = pd.DataFrame(
            {
                "i": [1, 2, 3],
                "j": [4, 5, 6],
                "k": [7, 8, 9],
                "col1": ["A", "B", "B"],
                "col2": [4.5, 5.3, 6.2],
            }
        )

        with mock.patch("evo.common.io.upload.StorageDestination") as mock_destination:
            mock_destination.upload_file = mock.AsyncMock()
            new_version = await block_model.update_attributes(
                new_data,
                new_columns=["col1", "col2"],
                units={"col2": "g/t"},
            )
            mock_destination.upload_file.assert_called_once()

        self.assertEqual(new_version.version_id, 2)
        self.assertEqual(block_model.version.version_id, 2)
        self.assertIn("col1", block_model.cell_data.columns)
        self.assertIn("col2", block_model.cell_data.columns)


class TestTypedTypes(TestWithConnector):
    """Test the typed type classes."""

    def test_point3(self) -> None:
        """Test Point3 named tuple."""
        p = Point3(1.0, 2.0, 3.0)
        self.assertEqual(p.x, 1.0)
        self.assertEqual(p.y, 2.0)
        self.assertEqual(p.z, 3.0)

    def test_size3i(self) -> None:
        """Test Size3i named tuple."""
        s = Size3i(10, 20, 30)
        self.assertEqual(s.nx, 10)
        self.assertEqual(s.ny, 20)
        self.assertEqual(s.nz, 30)
        self.assertEqual(s.total_size, 6000)

    def test_size3d(self) -> None:
        """Test Size3d named tuple."""
        s = Size3d(1.5, 2.5, 3.5)
        self.assertEqual(s.dx, 1.5)
        self.assertEqual(s.dy, 2.5)
        self.assertEqual(s.dz, 3.5)

    def test_bounding_box_from_origin_and_size(self) -> None:
        """Test BoundingBox.from_origin_and_size class method."""
        from evo.blockmodels.typed import BoundingBox

        bbox = BoundingBox.from_origin_and_size(
            origin=Point3(0, 0, 0),
            size=Size3i(10, 20, 30),
            cell_size=Size3d(1.0, 2.0, 3.0),
        )
        self.assertEqual(bbox.x_min, 0)
        self.assertEqual(bbox.x_max, 10)
        self.assertEqual(bbox.y_min, 0)
        self.assertEqual(bbox.y_max, 40)
        self.assertEqual(bbox.z_min, 0)
        self.assertEqual(bbox.z_max, 90)


def _make_block_model_instance(context, client):
    """Helper to create a RegularBlockModel instance for testing base class methods."""
    from evo.blockmodels.data import BlockModel as BlockModelData
    from evo.blockmodels.data import RegularGridDefinition, Version

    environment = context.get_environment()
    metadata = BlockModelData(
        environment=environment,
        id=BM_UUID,
        name="Test BM",
        description="Test Block Model",
        created_at=DATE,
        created_by=USER,
        grid_definition=RegularGridDefinition(
            model_origin=[0, 0, 0],
            rotations=[(RotationAxis.x, 20)],
            n_blocks=[10, 10, 10],
            block_size=[1.0, 1.0, 1.0],
        ),
        coordinate_reference_system="EPSG:4326",
        size_unit_id="m",
        bbox=BM_BBOX,
        last_updated_at=DATE,
        last_updated_by=USER,
        geoscience_object_id=GOOSE_UUID,
    )
    version = Version(
        bm_uuid=BM_UUID,
        version_id=1,
        version_uuid=FIRST_VERSION.version_uuid,
        created_at=DATE,
        created_by=USER,
        comment="",
        bbox=None,
        base_version_id=None,
        parent_version_id=0,
        columns=[
            models.Column(col_id=str(uuid.uuid4()), title="Au", data_type=models.DataType.Float64),
            models.Column(col_id=str(uuid.uuid4()), title="density", data_type=models.DataType.Float64),
        ],
        groups=[],
        geoscience_version_id="2",
    )
    cell_data = pd.DataFrame(
        {
            "i": [1, 2, 3],
            "j": [4, 5, 6],
            "k": [7, 8, 9],
            "Au": [1.5, 2.3, 3.1],
            "density": [2.7, 2.8, 2.6],
        }
    )

    return RegularBlockModel(
        client=client,
        metadata=metadata,
        version=version,
        cell_data=cell_data,
        context=context,
    )


class TestBaseTypedBlockModelToDataframe(TestWithConnector, TestWithStorage):
    """Tests for BaseTypedBlockModel.to_dataframe method inherited by RegularBlockModel."""

    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    async def test_to_dataframe_default(self) -> None:
        """Test to_dataframe with default parameters (latest version, all columns)."""
        test_df = pd.DataFrame({"x": [0.5, 1.5], "y": [0.5, 1.5], "z": [0.5, 1.5], "Au": [1.5, 2.3]})
        test_table = pyarrow.Table.from_pandas(test_df)

        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        with mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query:
            mock_query.return_value = test_table
            df = await block_model.to_dataframe()

        mock_query.assert_called_once()
        call_kwargs = mock_query.call_args
        self.assertEqual(call_kwargs.kwargs["bm_id"], BM_UUID)
        self.assertEqual(call_kwargs.kwargs["columns"], ["*"])
        self.assertIsNone(call_kwargs.kwargs["version_uuid"])
        self.assertEqual(len(df), 2)
        self.assertIn("Au", df.columns)

    async def test_to_dataframe_specific_version(self) -> None:
        """Test to_dataframe with a specific version UUID."""
        specific_version = uuid.uuid4()
        test_df = pd.DataFrame({"x": [0.5], "y": [0.5], "z": [0.5], "Au": [1.5]})
        test_table = pyarrow.Table.from_pandas(test_df)

        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        with mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query:
            mock_query.return_value = test_table
            await block_model.to_dataframe(version_uuid=specific_version)

        call_kwargs = mock_query.call_args
        self.assertEqual(call_kwargs.kwargs["version_uuid"], specific_version)

    async def test_to_dataframe_selected_columns(self) -> None:
        """Test to_dataframe with specific columns."""
        test_df = pd.DataFrame({"x": [0.5], "y": [0.5], "z": [0.5], "Au": [1.5]})
        test_table = pyarrow.Table.from_pandas(test_df)

        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        with mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query:
            mock_query.return_value = test_table
            await block_model.to_dataframe("x", "Au")

        call_kwargs = mock_query.call_args
        self.assertEqual(call_kwargs.kwargs["columns"], ["x", "Au"])

    async def test_to_dataframe_columns_keyword_is_deprecated(self) -> None:
        """The legacy columns= keyword still works but warns."""
        test_table = pyarrow.Table.from_pandas(pd.DataFrame({"Au": [1.5]}))

        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        with mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query:
            mock_query.return_value = test_table
            with self.assertWarns(DeprecationWarning) as caught:
                await block_model.to_dataframe(columns=["Au"])

        self.assertEqual(caught.filename, __file__)
        self.assertEqual(mock_query.call_args.kwargs["columns"], ["Au"])

    async def test_to_dataframe_empty_columns_keyword_requests_all(self) -> None:
        test_table = pyarrow.Table.from_pandas(pd.DataFrame({"Au": [1.5]}))

        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        with mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query:
            mock_query.return_value = test_table
            with self.assertWarns(DeprecationWarning):
                await block_model.to_dataframe(columns=[])

        self.assertEqual(mock_query.call_args.kwargs["columns"], ["*"])

    async def test_to_dataframe_rejects_positional_and_keyword_columns(self) -> None:
        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        with mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query:
            with self.assertRaises(TypeError):
                await block_model.to_dataframe("x", columns=["Au"])

        mock_query.assert_not_called()


class TestBaseTypedBlockModelAddAttribute(TestWithConnector, TestWithStorage):
    """Tests for BaseTypedBlockModel.add_attribute method."""

    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    async def test_add_attribute(self) -> None:
        """Test adding a new attribute to a block model."""
        self.transport.set_request_handler(
            UpdateTypedBlockModelRequestHandler(
                update_result=UPDATE_RESULT,
                job_response=JobResponse(
                    job_status=JobStatus.COMPLETE,
                    payload=SECOND_VERSION,
                ),
            )
        )

        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        new_data = pd.DataFrame(
            {
                "i": [1, 2, 3],
                "j": [4, 5, 6],
                "k": [7, 8, 9],
                "Cu": [0.5, 0.7, 0.3],
            }
        )

        with mock.patch("evo.common.io.upload.StorageDestination") as mock_destination:
            mock_destination.upload_file = mock.AsyncMock()
            version = await block_model.add_attribute(new_data, "Cu", unit="pct")
            mock_destination.upload_file.assert_called_once()

        self.assertEqual(version.version_id, 2)

    async def test_add_attribute_without_unit(self) -> None:
        """Test adding a new attribute without a unit."""
        self.transport.set_request_handler(
            UpdateTypedBlockModelRequestHandler(
                update_result=UPDATE_RESULT,
                job_response=JobResponse(
                    job_status=JobStatus.COMPLETE,
                    payload=SECOND_VERSION,
                ),
            )
        )

        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        new_data = pd.DataFrame(
            {
                "i": [1, 2, 3],
                "j": [4, 5, 6],
                "k": [7, 8, 9],
                "category": ["A", "B", "C"],
            }
        )

        with mock.patch("evo.common.io.upload.StorageDestination") as mock_destination:
            mock_destination.upload_file = mock.AsyncMock()
            version = await block_model.add_attribute(new_data, "category")
            mock_destination.upload_file.assert_called_once()

        self.assertEqual(version.version_id, 2)


class TestBaseTypedBlockModelSetAttributeUnits(TestWithConnector, TestWithStorage):
    """Tests for BaseTypedBlockModel.set_attribute_units method."""

    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    async def test_set_attribute_units(self) -> None:
        """Test setting units for attributes on a block model."""
        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        mock_version = _mock_version(2, uuid.uuid4(), "3")

        with mock.patch.object(BlockModelAPIClient, "update_column_metadata") as mock_update:
            mock_update.return_value = mock_version
            version = await block_model.set_attribute_units({"Au": "g/t", "density": "t/m3"})

        mock_update.assert_called_once_with(
            bm_id=BM_UUID,
            column_updates={"Au": "g/t", "density": "t/m3"},
        )
        self.assertEqual(version.version_id, 2)
        # Internal version should be updated
        self.assertEqual(block_model.version.version_id, 2)


class TestBaseTypedBlockModelVersionsAndMetadata(TestWithConnector, TestWithStorage):
    """Tests for BaseTypedBlockModel.get_versions and get_block_model_metadata methods."""

    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    async def test_get_versions(self) -> None:
        """Test retrieving all versions of a block model."""
        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        v1 = _mock_version(1, uuid.uuid4(), "2")
        v2 = _mock_version(2, uuid.uuid4(), "3")

        with mock.patch.object(BlockModelAPIClient, "list_versions") as mock_list:
            mock_list.return_value = [v2, v1]
            versions = await block_model.get_versions()

        mock_list.assert_called_once_with(BM_UUID)
        self.assertEqual(len(versions), 2)
        self.assertEqual(versions[0].version_id, 2)
        self.assertEqual(versions[1].version_id, 1)

    async def test_get_block_model_metadata(self) -> None:
        """Test retrieving full block model metadata."""
        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        mock_metadata = _mock_block_model(self.environment)

        with mock.patch.object(BlockModelAPIClient, "get_block_model") as mock_get:
            mock_get.return_value = client._bm_from_model(mock_metadata)
            metadata = await block_model.get_block_model_metadata()

        mock_get.assert_called_once_with(BM_UUID)
        self.assertEqual(metadata.id, BM_UUID)
        self.assertEqual(metadata.name, "Test BM")


class TestBaseTypedBlockModelColumnIdMap(TestWithConnector, TestWithStorage):
    """Tests for BaseTypedBlockModel._get_column_id_map method."""

    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    def test_get_column_id_map(self) -> None:
        """Test that _get_column_id_map correctly maps column names to UUIDs."""
        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        col_id_map = block_model._get_column_id_map()

        self.assertIn("Au", col_id_map)
        self.assertIn("density", col_id_map)
        self.assertEqual(len(col_id_map), 2)

    def test_get_column_id_map_with_invalid_uuid(self) -> None:
        """Test that _get_column_id_map skips columns with invalid UUIDs."""
        from evo.blockmodels.data import BlockModel as BlockModelData
        from evo.blockmodels.data import RegularGridDefinition, Version

        client = BlockModelAPIClient.from_context(self.context)

        version = Version(
            bm_uuid=BM_UUID,
            version_id=1,
            version_uuid=FIRST_VERSION.version_uuid,
            created_at=DATE,
            created_by=USER,
            comment="",
            bbox=None,
            base_version_id=None,
            parent_version_id=0,
            columns=[
                models.Column(col_id="i", title="i_idx", data_type=models.DataType.UInt32),
                models.Column(col_id=str(uuid.uuid4()), title="Au", data_type=models.DataType.Float64),
            ],
            groups=[],
            geoscience_version_id="2",
        )

        metadata = BlockModelData(
            environment=self.environment,
            id=BM_UUID,
            name="Test BM",
            description=None,
            created_at=DATE,
            created_by=USER,
            grid_definition=RegularGridDefinition(
                model_origin=[0, 0, 0],
                rotations=[],
                n_blocks=[10, 10, 10],
                block_size=[1.0, 1.0, 1.0],
            ),
            coordinate_reference_system=None,
            size_unit_id=None,
            bbox=BM_BBOX,
            last_updated_at=DATE,
            last_updated_by=USER,
            geoscience_object_id=GOOSE_UUID,
        )

        block_model = RegularBlockModel(
            client=client,
            metadata=metadata,
            version=version,
            cell_data=pd.DataFrame(),
            context=self.context,
        )

        col_id_map = block_model._get_column_id_map()

        # "i" column has non-UUID col_id, should be skipped
        self.assertNotIn("i_idx", col_id_map)
        self.assertIn("Au", col_id_map)
        self.assertEqual(len(col_id_map), 1)


class TestBaseTypedBlockModelRefresh(TestWithConnector, TestWithStorage):
    """Tests for BaseTypedBlockModel.refresh method."""

    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    async def test_refresh(self) -> None:
        """Test refreshing a block model updates metadata, data, and version."""
        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        refreshed_df = pd.DataFrame(
            {"x": [0.5, 1.5, 2.5], "y": [0.5, 1.5, 2.5], "z": [0.5, 1.5, 2.5], "Au": [5.0, 6.0, 7.0]}
        )
        refreshed_table = pyarrow.Table.from_pandas(refreshed_df)
        new_version = _mock_version(2, uuid.uuid4(), "3")

        mock_bm = _mock_block_model(self.environment)

        with (
            mock.patch.object(BlockModelAPIClient, "get_block_model") as mock_get,
            mock.patch.object(BlockModelAPIClient, "query_block_model_as_table") as mock_query,
            mock.patch.object(BlockModelAPIClient, "list_versions") as mock_list,
            mock.patch.object(BlockModelAPIClient, "get_version") as mock_get_version,
        ):
            mock_get.return_value = client._bm_from_model(mock_bm)
            mock_query.return_value = refreshed_table
            mock_list.return_value = [new_version]
            mock_get_version.return_value = _version_from_model(new_version)

            await block_model.refresh()

        self.assertEqual(block_model.version.version_id, 2)
        self.assertEqual(len(block_model.cell_data), 3)
        self.assertIn("Au", block_model.cell_data.columns)


class TestBaseTypedBlockModelGetContext(TestWithConnector, TestWithStorage):
    """Tests for RegularBlockModel._get_context method."""

    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.setup_universal_headers(get_header_metadata("evo.blockmodels.client"))
        self._context = StaticContext.from_environment(
            environment=self.environment,
            connector=self.connector,
            cache=self.cache,
        )

    @property
    def context(self):
        return self._context

    def test_get_context_returns_provided_context(self) -> None:
        """Test _get_context returns the context provided at construction."""
        client = BlockModelAPIClient.from_context(self.context)
        block_model = _make_block_model_instance(self.context, client)

        ctx = block_model._get_context()
        self.assertEqual(ctx.get_environment(), self.context.get_environment())

    def test_get_context_builds_from_client_when_none(self) -> None:
        """Test _get_context builds a StaticContext from client when no context provided."""
        from evo.blockmodels.data import BlockModel as BlockModelData
        from evo.blockmodels.data import RegularGridDefinition, Version

        client = BlockModelAPIClient.from_context(self.context)

        metadata = BlockModelData(
            environment=self.environment,
            id=BM_UUID,
            name="Test BM",
            description=None,
            created_at=DATE,
            created_by=USER,
            grid_definition=RegularGridDefinition(
                model_origin=[0, 0, 0],
                rotations=[],
                n_blocks=[10, 10, 10],
                block_size=[1.0, 1.0, 1.0],
            ),
            coordinate_reference_system=None,
            size_unit_id=None,
            bbox=BM_BBOX,
            last_updated_at=DATE,
            last_updated_by=USER,
            geoscience_object_id=GOOSE_UUID,
        )
        version = Version(
            bm_uuid=BM_UUID,
            version_id=1,
            version_uuid=FIRST_VERSION.version_uuid,
            created_at=DATE,
            created_by=USER,
            comment="",
            bbox=None,
            base_version_id=None,
            parent_version_id=0,
            columns=[],
            groups=[],
            geoscience_version_id="2",
        )

        block_model = RegularBlockModel(
            client=client,
            metadata=metadata,
            version=version,
            cell_data=pd.DataFrame(),
            context=None,  # No context provided
        )

        ctx = block_model._get_context()
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx.get_environment(), self.environment)
