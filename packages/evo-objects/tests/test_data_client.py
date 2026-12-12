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

import asyncio
import hashlib
import json
import sys
import threading
import weakref
from unittest import mock
from uuid import UUID

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pandas.testing import assert_frame_equal
from parameterized import parameterized

from data import load_test_data
from evo.common import IFeedback, RequestMethod
from evo.common.exceptions import BadRequestException
from evo.common.io.exceptions import DataExistsError
from evo.common.test_tools import TestWithConnector, TestWithStorage
from evo.common.utils import NoFeedback, PartialFeedback, get_header_metadata
from evo.objects.exceptions import TableFormatError
from evo.objects.utils import ArrowTableFormat, KnownTableFormat, ObjectDataClient, table_formats
from helpers import NoImport, UnloadModule, get_sample_table_and_bytes


class TestObjectDataClient(TestWithConnector, TestWithStorage):
    def setUp(self) -> None:
        TestWithConnector.setUp(self)
        TestWithStorage.setUp(self)
        self.data_client = ObjectDataClient(environment=self.environment, connector=self.connector, cache=self.cache)
        self.setup_universal_headers(get_header_metadata(ObjectDataClient.__module__))

    def tearDown(self) -> None:
        # Clear cache between tests to avoid cached files interfering with subsequent tests.
        self.cache.clear_cache()

    @property
    def base_path(self) -> str:
        return f"geoscience-object/orgs/{self.environment.org_id}/workspaces/{self.environment.workspace_id}"

    async def test_conversion_save_and_hash_overlap_without_waiting_for_upload(self):
        frame = pd.DataFrame({"value": [1.0, 2.0]})
        save = self.data_client.save_table
        both_preparing = threading.Event()
        release_saves = threading.Event()
        upload_started = asyncio.Event()
        third_prepared = asyncio.Event()
        release_uploads = asyncio.Event()
        loop = asyncio.get_running_loop()
        lock = threading.Lock()
        workers = []

        def blocked_save(table, table_format=None):
            with lock:
                workers.append(threading.get_ident())
                if len(workers) == 2:
                    both_preparing.set()
                if len(workers) == 3:
                    loop.call_soon_threadsafe(third_prepared.set)
            if not release_saves.wait(5):
                raise TimeoutError("test did not release preparation")
            return save(table, table_format)

        async def upload(*args, **kwargs):
            upload_started.set()
            await release_uploads.wait()

        with (
            mock.patch.object(self.data_client, "save_table", side_effect=blocked_save),
            mock.patch("evo.objects.io.ObjectDataUpload.upload_from_cache", side_effect=upload),
        ):
            tasks = [asyncio.create_task(self.data_client.upload_dataframe(frame)) for _ in range(2)]
            try:
                self.assertTrue(await asyncio.to_thread(both_preparing.wait, 3))
                self.assertNotIn(threading.get_ident(), workers)
                self.assertEqual(2, len(set(workers)))
                release_saves.set()
                await asyncio.wait_for(upload_started.wait(), 3)
                tasks.append(asyncio.create_task(self.data_client.upload_dataframe(frame)))
                await asyncio.wait_for(third_prepared.wait(), 3)
                self.assertEqual(3, len(workers))
                release_uploads.set()
                results = await asyncio.wait_for(asyncio.gather(*tasks), 3)
            finally:
                release_saves.set()
                release_uploads.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(results[0], results[1])

    async def test_prepared_arrow_tables_are_not_retained_during_upload(self):
        references = {}
        uploaded = []
        save = self.data_client.save_table
        loop = asyncio.get_running_loop()
        run_in_executor = loop.run_in_executor
        jobs = []

        def submit(executor, function, *args):
            future = run_in_executor(executor, function, *args)
            # The event loop can resume an upload before the executor drops its callable and future.
            jobs.append((function, args, future))
            return future

        def record_table(table, table_format=None):
            table_info = save(table, table_format)
            references[table_info["data"]] = weakref.ref(table)
            return table_info

        async def upload(data_upload, *args, **kwargs):
            # Sibling tables may still be preparing concurrently, but this table must already be released.
            uploaded.append(data_upload.name)
            self.assertIsNone(references[data_upload.name]())

        # A plain function avoids Mock retaining its call arguments (the Arrow tables).
        with (
            mock.patch.object(loop, "run_in_executor", new=submit),
            mock.patch.object(self.data_client, "save_table", new=record_table),
            mock.patch("evo.objects.io.ObjectDataUpload.upload_from_cache", new=upload),
        ):
            await self.data_client.upload_dataframe(pd.DataFrame({"value": [1.0, 2.0]}))
            await self.data_client.upload_category_dataframe(pd.DataFrame({"value": ["sand", "clay"]}))
        self.assertEqual(3, len(uploaded))

    async def test_concurrent_identical_uploads_share_one_cached_file(self):
        table = pa.table({name: pa.array(range(20_000), type=pa.float64()) for name in "xyz"})
        uploaded = []

        def read(filename):
            with filename.open("rb") as file:
                return file.read()

        async def upload(data_upload, filename, **kwargs):
            # Read in a worker thread, so uploads overlap with the preparation of identical tables.
            uploaded.append(await asyncio.to_thread(read, filename))

        with mock.patch("evo.objects.io.ObjectDataUpload.upload_from_path", new=upload):
            results = await asyncio.gather(*(self.data_client.upload_table(table) for _ in range(16)))

        names = {result["data"] for result in results}
        self.assertEqual(1, len(names))
        self.assertEqual(names, {path.name for path in self.data_client.cache_location.iterdir()})
        self.assertEqual(16, len(uploaded))
        self.assertEqual(names, {hashlib.sha256(content).hexdigest() for content in uploaded})

    async def test_dataframe_upload_preserves_table_overrides(self):
        frame = pd.DataFrame({"value": [1.0, 2.0]})
        with mock.patch.object(self.data_client, "upload_table", return_value={"data": "override"}) as upload:
            self.assertEqual({"data": "override"}, await self.data_client.upload_dataframe(frame))
        upload.assert_awaited_once()
        self.assertEqual([1.0, 2.0], upload.call_args.args[0].column(0).to_pylist())

    async def test_category_dataframe_upload_preserves_category_override(self):
        with mock.patch.object(self.data_client, "upload_category_table", return_value={"data": "override"}) as upload:
            result = await self.data_client.upload_category_dataframe(pd.DataFrame({"value": ["sand"]}))
        self.assertEqual({"data": "override"}, result)
        upload.assert_awaited_once()

    @parameterized.expand(
        [
            ("with_explicit_table_format", True),
            ("with_implicit_table_format", False),
        ]
    )
    def test_save_table(self, _name: str, pass_table_format: bool) -> None:
        """Test saving tabular data using pyarrow."""
        with (
            mock.patch("evo.objects.utils.table_formats.get_known_format") as mock_get_known_format,
            mock.patch("evo.common.io.upload.StorageDestination") as mock_destination,
        ):
            mock_table = mock.Mock()
            mock_get_known_format.return_value = mock_known_format = mock.Mock(spec=KnownTableFormat)
            mock_known_format.save_table.return_value = mock_table_info = {}

            if pass_table_format:
                actual_table_info = self.data_client.save_table(mock_table, table_format=mock_known_format)
            else:
                actual_table_info = self.data_client.save_table(mock_table)

        if pass_table_format:
            mock_get_known_format.assert_not_called()
        else:
            mock_get_known_format.assert_called_once_with(mock_table, table_formats=None)
        mock_known_format.save_table.assert_called_once_with(
            table=mock_table, destination=self.data_client.cache_location
        )
        mock_destination.upload_file.assert_not_called()
        self.transport.assert_no_requests()
        self.assertIs(mock_table_info, actual_table_info)

    def save_table_with_table_format_list(self) -> None:
        """Test saving tabular data using pyarrow with specified table format."""
        with (
            mock.patch("evo.objects.utils.table_formats.get_known_format") as mock_get_known_format,
            mock.patch("evo.common.io.upload.StorageDestination") as mock_destination,
        ):
            sample_table, _ = get_sample_table_and_bytes(table_formats.FLOAT_ARRAY_2, 1)

            mock_known_format = mock.Mock(wraps=table_formats.FLOAT_ARRAY_2)
            mock_known_format.save_table.return_value = mock_table_info = {}
            mock_get_known_format.return_value = mock_known_format
            actual_table_info = self.data_client.save_table(
                sample_table, table_format=[table_formats.FLOAT_ARRAY_2, mock_known_format]
            )

            mock_get_known_format.assert_called_once_with(
                table_formats=[table_formats.FLOAT_ARRAY_2, mock_known_format]
            )

        mock_known_format.save_table.assert_called_once_with(
            table=sample_table, destination=self.data_client.cache_location
        )
        mock_destination.upload_file.assert_not_called()
        self.transport.assert_no_requests()
        self.assertIs(mock_table_info, actual_table_info)

    @parameterized.expand(
        [
            ("with_explicit_table_format", True),
            ("with_implicit_table_format", False),
        ]
    )
    def test_save_dataframe(self, _name: str, pass_table_format: bool) -> None:
        """Test saving tabular data using pandas."""
        with (
            mock.patch("evo.objects.utils.table_formats.get_known_format") as mock_get_known_format,
            mock.patch("evo.common.io.upload.StorageDestination") as mock_destination,
            mock.patch("evo.objects.utils.data._table_from_dataframe") as mock_table_from_dataframe,
        ):
            mock_table_from_dataframe.return_value = mock_table = mock.Mock()
            mock_get_known_format.return_value = mock_known_format = mock.Mock(spec=KnownTableFormat)
            mock_known_format.save_table.return_value = mock_table_info = {}

            mock_dataframe = mock.Mock()
            if pass_table_format:
                actual_table_info = self.data_client.save_dataframe(mock_dataframe, table_format=mock_known_format)
            else:
                actual_table_info = self.data_client.save_dataframe(mock_dataframe)

        mock_table_from_dataframe.assert_called_once_with(mock_dataframe)
        if pass_table_format:
            mock_get_known_format.assert_not_called()
        else:
            mock_get_known_format.assert_called_once_with(mock_table, table_formats=None)
        mock_known_format.save_table.assert_called_once_with(
            table=mock_table, destination=self.data_client.cache_location
        )
        mock_destination.upload_file.assert_not_called()
        self.transport.assert_no_requests()
        self.assertIs(mock_table_info, actual_table_info)

    def test_save_dataframe_uses_format_schema_without_pandas_metadata(self) -> None:
        dataframe = pd.DataFrame({"value": pd.array([2**63 - 1, None], dtype="Int64")}, index=[5, 3])
        with mock.patch(
            "evo.objects.utils.data.ArrowTableFormat.from_pandas", wraps=ArrowTableFormat.from_pandas
        ) as infer_format:
            table_info = self.data_client.save_dataframe(dataframe)

        infer_format.assert_called_once_with(dataframe)
        table = pq.ParquetFile(self.data_client.cache_location / table_info["data"]).read()
        self.assertNotIn(b"pandas", table.schema.metadata or {})
        self.assertEqual(["value"], table.column_names)
        self.assertEqual(pa.int64(), table.column("value").type)
        self.assertEqual([2**63 - 1, None], table.column("value").to_pylist())
        self.transport.assert_no_requests()

    async def test_upload_referenced_data(self) -> None:
        put_data_response = load_test_data("put_data_batch.json")[:5]
        test_pointset = {
            "name": "Test Pointset",
            "uuid": None,
            "bounding_box": {"min_x": 0.0, "max_x": 0.0, "min_y": 0.0, "max_y": 0.0, "min_z": 0.0, "max_z": 0.0},
            "coordinate_reference_system": "unspecified",
            "locations": {
                "attributes": [
                    {
                        "name": f"Test Attribute {n}",
                        "nan_description": {"values": []},
                        "values": {
                            "data": data["name"],
                            "length": 0,
                            "width": 1,
                            "data_type": "float64",
                        },
                        "attribute_type": "scalar",
                    }
                    for n, data in enumerate(put_data_response[1:])
                ],
                "coordinates": {
                    "data": put_data_response[0]["name"],
                    "length": 0,
                    "width": 3,
                    "data_type": "float64",
                },
            },
            "schema": "/objects/pointset/1.1.0/pointset.schema.json",
        }

        data_by_name = {}
        for data in put_data_response:
            data_by_name[data["name"]] = data
            if data["exists"] is False:
                # Create an empty file to simulate the data being present in the cache.
                (self.data_client.cache_location / data["name"]).touch()

        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(put_data_response)),
            mock.patch("evo.common.io.upload.StorageDestination", autospec=True) as mock_destination,
        ):

            async def _mock_upload_file_side_effect(*args, **kwargs):
                filename = kwargs["filename"]
                data = data_by_name.pop(filename.name)
                actual_upload_url = await kwargs["url_generator"]()
                self.assertEqual(data["upload_url"], actual_upload_url)
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIsInstance(kwargs["fb"], PartialFeedback)

            mock_destination.upload_file.side_effect = _mock_upload_file_side_effect
            await self.data_client.upload_referenced_data(test_pointset, mock.Mock(spec=IFeedback))

        self.assert_request_made(
            method=RequestMethod.PUT,
            path=f"{self.base_path}/data",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            body=[{"name": data["name"]} for data in put_data_response[1:]] + [{"name": put_data_response[0]["name"]}],
        )

    @parameterized.expand(["referenced", "table"])
    async def test_upload_failure_preserves_exception_and_identifies_data(self, upload_type: str) -> None:
        response = load_test_data("put_data_batch.json")[:1]
        name = response[0]["name"]
        (self.data_client.cache_location / name).touch()
        error = ConnectionError("Storage unavailable")
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(response)),
            mock.patch("evo.common.io.upload.StorageDestination", autospec=True) as destination,
            mock.patch("evo.objects.utils.data.logger") as logger,
            self.assertRaises(ConnectionError) as cm,
        ):
            destination.upload_file.side_effect = error
            if upload_type == "referenced":
                await self.data_client.upload_referenced_data({"coordinates": {"data": name}})
            else:
                table, _ = get_sample_table_and_bytes(table_formats.FLOAT_ARRAY_2, 1)
                with mock.patch.object(self.data_client, "save_table", return_value={"data": name}):
                    await self.data_client.upload_table(table)
        self.assertIs(error, cm.exception)
        context = (
            "\n".join(getattr(error, "__notes__", []))
            if sys.version_info >= (3, 11)
            else "\n".join(call.args[0] for call in logger.error.call_args_list)
        )
        self.assertIn("While uploading", context)
        self.assertIn(name, context)

    async def test_upload_url_failure_reports_upload_stage(self) -> None:
        with (
            self.transport.set_http_response(status_code=400, content='{"title": "Bad request"}'),
            mock.patch("evo.objects.utils.data.logger") as logger,
            self.assertRaises(BadRequestException) as cm,
        ):
            await self.data_client.upload_referenced_data({"coordinates": {"data": "0" * 64}})
        context = (
            "\n".join(getattr(cm.exception, "__notes__", []))
            if sys.version_info >= (3, 11)
            else logger.error.call_args.args[0]
        )
        self.assertIn("While uploading referenced data", context)

    def test_incompatible_table_is_reported_as_preparation_not_upload(self) -> None:
        with (
            mock.patch("evo.objects.utils.data.logger") as logger,
            self.assertRaises(TableFormatError) as cm,
        ):
            self.data_client.save_table(pa.table({"value": ["text"]}), table_format=table_formats.FLOAT_ARRAY_2)
        context = (
            "\n".join(getattr(cm.exception, "__notes__", []))
            if sys.version_info >= (3, 11)
            else logger.error.call_args.args[0]
        )
        self.assertIn("While preparing an Arrow table for Evo Parquet storage", context)
        self.assertNotIn("While uploading", context)
        self.transport.assert_no_requests()

    @parameterized.expand(
        [
            ("with_explicit_table_format", True),
            ("with_implicit_table_format", False),
        ]
    )
    async def test_upload_table(self, _name: str, pass_table_format: bool) -> None:
        """Test uploading tabular data using pyarrow or pandas."""
        put_data_response = load_test_data("put_data.json")
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(put_data_response)),
            mock.patch("evo.objects.utils.table_formats.get_known_format") as mock_get_known_format,
            mock.patch("evo.common.io.upload.StorageDestination", autospec=True) as mock_destination,
        ):
            mock_table = mock.Mock()
            mock_get_known_format.return_value = mock_known_format = mock.Mock(spec=KnownTableFormat)
            mock_known_format.save_table.return_value = mock_table_info = {}
            mock_table_info["data"] = mock_data_id = put_data_response[0]["name"]

            async def _mock_upload_file_side_effect(*args, **kwargs):
                expected_filename = self.data_client.cache_location / mock_data_id
                expected_upload_url = put_data_response[0].get("upload_url")
                actual_upload_url = await kwargs["url_generator"]()
                self.assertEqual(expected_filename, kwargs["filename"])
                self.assertEqual(expected_upload_url, actual_upload_url)
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIs(NoFeedback, kwargs["fb"])

            mock_destination.upload_file.side_effect = _mock_upload_file_side_effect

            if pass_table_format:
                actual_table_info = await self.data_client.upload_table(mock_table, table_format=mock_known_format)
            else:
                actual_table_info = await self.data_client.upload_table(mock_table)

        if pass_table_format:
            mock_get_known_format.assert_not_called()
        else:
            mock_get_known_format.assert_called_once_with(mock_table, table_formats=None)
        mock_known_format.save_table.assert_called_once_with(
            table=mock_table, destination=self.data_client.cache_location
        )
        mock_destination.upload_file.assert_called_once()
        self.assert_request_made(
            method=RequestMethod.PUT,
            path=f"{self.base_path}/data",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            body=[{"name": mock_data_id}],
        )
        self.assertIs(mock_table_info, actual_table_info)

    @parameterized.expand(
        [
            ("with_explicit_table_format", True),
            ("with_implicit_table_format", False),
        ]
    )
    async def test_upload_dataframe(self, _name: str, pass_table_format: bool) -> None:
        """Test uploading tabular data using pyarrow or pandas."""
        put_data_response = load_test_data("put_data.json")
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(put_data_response)),
            mock.patch("evo.objects.utils.table_formats.get_known_format") as mock_get_known_format,
            mock.patch("evo.common.io.upload.StorageDestination", autospec=True) as mock_destination,
            mock.patch("evo.objects.utils.data._table_from_dataframe") as mock_table_from_dataframe,
        ):
            mock_table_from_dataframe.return_value = mock_table = mock.Mock()
            mock_get_known_format.return_value = mock_known_format = mock.Mock(spec=KnownTableFormat)
            mock_known_format.save_table.return_value = mock_table_info = {}
            mock_table_info["data"] = mock_data_id = put_data_response[0]["name"]

            async def _mock_upload_file_side_effect(*args, **kwargs):
                expected_filename = self.data_client.cache_location / mock_data_id
                expected_upload_url = put_data_response[0].get("upload_url")
                actual_upload_url = await kwargs["url_generator"]()
                self.assertEqual(expected_filename, kwargs["filename"])
                self.assertEqual(expected_upload_url, actual_upload_url)
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIs(NoFeedback, kwargs["fb"])

            mock_destination.upload_file.side_effect = _mock_upload_file_side_effect

            mock_dataframe = mock.Mock()
            if pass_table_format:
                actual_table_info = await self.data_client.upload_dataframe(
                    mock_dataframe, table_format=mock_known_format
                )
            else:
                actual_table_info = await self.data_client.upload_dataframe(mock_dataframe)

        mock_table_from_dataframe.assert_called_once_with(mock_dataframe)
        if pass_table_format:
            mock_get_known_format.assert_not_called()
        else:
            mock_get_known_format.assert_called_once_with(mock_table, table_formats=None)
        mock_known_format.save_table.assert_called_once_with(
            table=mock_table, destination=self.data_client.cache_location
        )
        mock_destination.upload_file.assert_called_once()
        self.assert_request_made(
            method=RequestMethod.PUT,
            path=f"{self.base_path}/data",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            body=[{"name": mock_data_id}],
        )
        self.assertIs(mock_table_info, actual_table_info)

    async def test_upload_table_exists(self) -> None:
        """Test uploading tabular data using pyarrow when the table exists."""
        put_data_response = load_test_data("put_data_exists.json")
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(put_data_response)),
            mock.patch("evo.objects.utils.table_formats.get_known_format") as mock_get_known_format,
            mock.patch("evo.common.io.upload.StorageDestination", autospec=True) as mock_destination,
        ):
            mock_table = mock.Mock()
            mock_get_known_format.return_value = mock_known_format = mock.Mock(spec=KnownTableFormat)
            mock_known_format.save_table.return_value = mock_table_info = {}
            mock_table_info["data"] = mock_data_id = put_data_response[0]["name"]

            async def _mock_upload_file_side_effect(*args, **kwargs):
                expected_filename = self.data_client.cache_location / mock_data_id
                self.assertEqual(expected_filename, kwargs["filename"])
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIs(NoFeedback, kwargs["fb"])

                with self.assertRaises(DataExistsError) as cm:
                    await kwargs["url_generator"]()
                raise cm.exception  # upload_table() should catch this exception.

            mock_destination.upload_file.side_effect = _mock_upload_file_side_effect
            actual_table_info = await self.data_client.upload_table(mock_table)

        mock_get_known_format.assert_called_once_with(mock_table, table_formats=None)
        mock_known_format.save_table.assert_called_once_with(
            table=mock_table, destination=self.data_client.cache_location
        )
        mock_destination.upload_file.assert_called_once()
        self.assert_request_made(
            method=RequestMethod.PUT,
            path=f"{self.base_path}/data",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            body=[{"name": mock_data_id}],
        )
        self.assertIs(mock_table_info, actual_table_info)

    async def test_upload_dataframe_exists(self) -> None:
        """Test uploading tabular data using pandas when the table exists."""
        put_data_response = load_test_data("put_data_exists.json")
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(put_data_response)),
            mock.patch("evo.objects.utils.table_formats.get_known_format") as mock_get_known_format,
            mock.patch("evo.common.io.upload.StorageDestination", autospec=True) as mock_destination,
            mock.patch("evo.objects.utils.data._table_from_dataframe") as mock_table_from_dataframe,
        ):
            mock_table_from_dataframe.return_value = mock_table = mock.Mock()
            mock_get_known_format.return_value = mock_known_format = mock.Mock(spec=KnownTableFormat)
            mock_known_format.save_table.return_value = mock_table_info = {}
            mock_table_info["data"] = mock_data_id = put_data_response[0]["name"]

            async def _mock_upload_file_side_effect(*args, **kwargs):
                expected_filename = self.data_client.cache_location / mock_data_id
                self.assertEqual(expected_filename, kwargs["filename"])
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIs(NoFeedback, kwargs["fb"])

                with self.assertRaises(DataExistsError) as cm:
                    await kwargs["url_generator"]()
                raise cm.exception  # upload_table() should catch this exception.

            mock_destination.upload_file.side_effect = _mock_upload_file_side_effect

            mock_dataframe = mock.Mock()
            actual_table_info = await self.data_client.upload_dataframe(mock_dataframe)

        mock_table_from_dataframe.assert_called_once_with(mock_dataframe)
        mock_get_known_format.assert_called_once_with(mock_table, table_formats=None)
        mock_known_format.save_table.assert_called_once_with(
            table=mock_table, destination=self.data_client.cache_location
        )
        mock_destination.upload_file.assert_called_once()
        self.assert_request_made(
            method=RequestMethod.PUT,
            path=f"{self.base_path}/data",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            body=[{"name": mock_data_id}],
        )
        self.assertIs(mock_table_info, actual_table_info)

    @parameterized.expand(
        [
            (
                "dictionary",
                pa.table({"Category": pa.array(["A", "B", "A", "C"], type=pa.dictionary(pa.int32(), pa.string()))}),
                pa.table(
                    {"key": pa.array([0, 1, 2], type=pa.int32()), "value": pa.array(["A", "B", "C"], type=pa.string())}
                ),
                pa.table({"Category": pa.array([0, 1, 0, 2], type=pa.int32())}),
                table_formats.INTEGER_ARRAY_1_INT32,
            ),
            (
                "string",
                pa.table({"Category": pa.array(["A", "B", "A", "C"], type=pa.string())}),
                pa.table(
                    {"key": pa.array([0, 1, 2], type=pa.int32()), "value": pa.array(["A", "B", "C"], type=pa.string())}
                ),
                pa.table({"Category": pa.array([0, 1, 0, 2], type=pa.int32())}),
                table_formats.INTEGER_ARRAY_1_INT32,
            ),
            (
                "multiple_columns",
                pa.table(
                    {
                        "Category": pa.array(["A", "B", "A", "C"], type=pa.string()),
                        "Other": pa.array(["B", "C", "B", "D"], type=pa.string()),
                    }
                ),
                pa.table(
                    {
                        "key": pa.array([0, 1, 2, 3], type=pa.int32()),
                        "value": pa.array(["A", "B", "C", "D"], type=pa.string()),
                    }
                ),
                pa.table(
                    {
                        "Category": pa.array([0, 1, 0, 2], type=pa.int32()),
                        "Other": pa.array([1, 2, 1, 3], type=pa.int32()),
                    }
                ),
                table_formats.INTEGER_ARRAY_MD_INT32,
            ),
            (
                "multiple_columns_chunked",
                pa.table(
                    {
                        "Category": pa.chunked_array(
                            [["A", "B"], ["A", "C"]], type=pa.dictionary(pa.int8(), pa.string())
                        ),
                        "Other": pa.array(["B", "C", "B", "D"], type=pa.string()),
                        "Extra": pa.chunked_array([["A"], ["B", "C"], ["A"]], type=pa.string()),
                    }
                ),
                pa.table(
                    {
                        "key": pa.array([0, 1, 2, 3], type=pa.int32()),
                        "value": pa.array(["A", "B", "C", "D"], type=pa.string()),
                    }
                ),
                pa.table(
                    {
                        "Category": pa.array([0, 1, 0, 2], type=pa.int32()),
                        "Other": pa.array([1, 2, 1, 3], type=pa.int32()),
                        "Extra": pa.array([0, 1, 2, 0], type=pa.int32()),
                    }
                ),
                table_formats.INTEGER_ARRAY_MD_INT32,
            ),
        ]
    )
    async def test_upload_category_table(
        self,
        _name: str,
        table: pa.Table,
        lookup_table: pa.Table,
        values_table: pa.Table,
        values_table_format: KnownTableFormat,
    ) -> None:
        """Test uploading categorical data using pandas."""
        with (
            mock.patch("evo.objects.utils.ObjectDataClient.upload_table") as mock_upload_table,
        ):

            def side_effect(table_to_upload, table_format=None, fb=None):
                return {"table": table_to_upload, "table_format": table_format}

            mock_upload_table.side_effect = side_effect
            category_info = await self.data_client.upload_category_table(table)

        self.assertEqual(mock_upload_table.call_count, 2)
        self.assertEqual(category_info["table"]["table"], lookup_table)
        self.assertEqual(category_info["table"]["table_format"], table_formats.LOOKUP_TABLE_INT32)
        self.assertEqual(category_info["values"]["table"], values_table)
        self.assertEqual(category_info["values"]["table_format"], values_table_format)

    async def test_upload_category_table_error(self) -> None:
        """Test uploading categorical data raises error for unsupported types."""
        table = pa.table({"Category": pa.array([1.0, 2.0, 1.0, 3.0], type=pa.float64())})
        with self.assertRaises(TableFormatError) as cm:
            await self.data_client.upload_category_table(table)
        assert "Category columns must be of type string" in str(cm.exception)

    async def test_upload_category_table_normalizes_mixed_dictionary_types(self) -> None:
        table = pa.table(
            {
                "ordered": pa.chunked_array(
                    [
                        pa.DictionaryArray.from_arrays(
                            pa.array(indices, type=pa.int32()),
                            pa.array(["B", "A"], type=pa.large_string()),
                            ordered=True,
                        )
                        for indices in ([0, None], [1, 0])
                    ]
                ),
                "unordered": pa.array(["C", "A", None, "B"], type=pa.dictionary(pa.int8(), pa.string())),
            }
        )
        saved_tables: list[pa.Table] = []

        def save_upload(table: pa.Table, *, table_format: KnownTableFormat, fb: IFeedback) -> dict:
            saved_tables.append(table)
            return self.data_client.save_table(table, table_format=table_format)

        with mock.patch.object(self.data_client, "upload_table", side_effect=save_upload):
            category_info = await self.data_client.upload_category_table(table)

        values, lookup = saved_tables
        self.assertEqual([pa.int32(), pa.int32()], values.schema.types)
        self.assertEqual([pa.int32(), pa.string()], lookup.schema.types)
        for name in table.column_names:
            restored = pa.DictionaryArray.from_arrays(values[name].combine_chunks(), lookup["value"].combine_chunks())
            self.assertEqual(table[name].to_pylist(), restored.to_pylist())
        for table_info in (category_info["values"], category_info["table"]):
            schema = pq.read_schema(self.data_client.cache_location / table_info["data"])
            self.assertNotIn(b"pandas", schema.metadata or {})

    @parameterized.expand(
        [
            (
                "category",
                pd.DataFrame({"Category": pd.Categorical(["A", "B", "A", "C"])}),
                pa.table(
                    {"key": pa.array([0, 1, 2], type=pa.int32()), "value": pa.array(["A", "B", "C"], type=pa.string())}
                ),
                pa.table({"Category": pa.array([0, 1, 0, 2], type=pa.int32())}),
                table_formats.INTEGER_ARRAY_1_INT32,
            ),
            (
                "ordered_category",
                pd.DataFrame({"Category": pd.Categorical(["A", "B", "A", "C"], ordered=True)}),
                pa.table(
                    {"key": pa.array([0, 1, 2], type=pa.int32()), "value": pa.array(["A", "B", "C"], type=pa.string())}
                ),
                pa.table({"Category": pa.array([0, 1, 0, 2], type=pa.int32())}),
                table_formats.INTEGER_ARRAY_1_INT32,
            ),
            (
                "large_string_category",
                pd.DataFrame(
                    {
                        "Category": pd.Categorical(
                            ["A", "B", "A", "C"],
                            categories=pd.Index(pd.array(["A", "B", "C"], dtype="string[pyarrow]")),
                        )
                    }
                ),
                pa.table(
                    {"key": pa.array([0, 1, 2], type=pa.int32()), "value": pa.array(["A", "B", "C"], type=pa.string())}
                ),
                pa.table({"Category": pa.array([0, 1, 0, 2], type=pa.int32())}),
                table_formats.INTEGER_ARRAY_1_INT32,
            ),
            (
                "string",
                pd.DataFrame({"Category": ["A", "B", "A", "C"]}),
                pa.table(
                    {"key": pa.array([0, 1, 2], type=pa.int32()), "value": pa.array(["A", "B", "C"], type=pa.string())}
                ),
                pa.table({"Category": pa.array([0, 1, 0, 2], type=pa.int32())}),
                table_formats.INTEGER_ARRAY_1_INT32,
            ),
            (
                "multiple_columns",
                pd.DataFrame({"Category": ["A", "B", "A", "C"], "Other": ["B", "C", "B", "D"]}),
                pa.table(
                    {
                        "key": pa.array([0, 1, 2, 3], type=pa.int32()),
                        "value": pa.array(["A", "B", "C", "D"], type=pa.string()),
                    }
                ),
                pa.table(
                    {
                        "Category": pa.array([0, 1, 0, 2], type=pa.int32()),
                        "Other": pa.array([1, 2, 1, 3], type=pa.int32()),
                    }
                ),
                table_formats.INTEGER_ARRAY_MD_INT32,
            ),
        ]
    )
    async def test_upload_category_dataframe(
        self,
        _name: str,
        dataframe: pd.DataFrame,
        lookup_table: pa.Table,
        values_table: pa.Table,
        values_table_format: KnownTableFormat,
    ) -> None:
        """Test uploading categorical data using pandas."""
        with (
            mock.patch("evo.objects.utils.ObjectDataClient.upload_table") as mock_upload_table,
        ):

            def side_effect(table, table_format=None, fb=None):
                return {"table": table, "table_format": table_format}

            mock_upload_table.side_effect = side_effect
            category_info = await self.data_client.upload_category_dataframe(dataframe)

        self.assertEqual(mock_upload_table.call_count, 2)
        self.assertEqual(category_info["table"]["table"], lookup_table)
        self.assertEqual(category_info["table"]["table_format"], table_formats.LOOKUP_TABLE_INT32)
        self.assertEqual(category_info["values"]["table"], values_table)
        self.assertEqual(category_info["values"]["table_format"], values_table_format)
        for table_info in (category_info["values"], category_info["table"]):
            table = table_info["table"]
            self.assertNotIn(b"pandas", table.schema.metadata or {})
            saved_info = self.data_client.save_table(table, table_format=table_info["table_format"])
            schema = pq.read_schema(self.data_client.cache_location / saved_info["data"])
            self.assertNotIn(b"pandas", schema.metadata or {})

    @parameterized.expand([("unordered", False), ("ordered", True)])
    async def test_category_dataframe_retains_dictionary_encoding(self, _name: str, ordered: bool) -> None:
        categories = pd.Index(pd.array(["B", "A"], dtype="string[pyarrow]"))
        dataframe = pd.DataFrame(
            {"Category": pd.Categorical(["A", "B", None], categories=categories, ordered=ordered)},
            index=[5, 3, 1],
        )
        with mock.patch.object(self.data_client, "upload_category_table", new_callable=mock.AsyncMock) as upload:
            await self.data_client.upload_category_dataframe(dataframe)

        (table,), _ = upload.await_args
        self.assertNotIn(b"pandas", table.schema.metadata or {})
        self.assertEqual(["Category"], table.column_names)
        self.assertTrue(pa.types.is_dictionary(table.column("Category").type))
        self.assertEqual(ordered, table.column("Category").type.ordered)
        self.assertEqual(["A", "B", None], table.column("Category").to_pylist())

    async def test_upload_dataframe_converts_large_string_via_schema(self) -> None:
        """Test that upload_dataframe converts large_string columns (from pandas string[pyarrow]) to string via schema."""
        dataframe = pd.DataFrame({"col": pd.Series(["A", "B", "C"], dtype="string[pyarrow]")})
        with mock.patch.object(self.data_client, "upload_table", new_callable=mock.AsyncMock) as mock_upload:
            mock_upload.return_value = {}
            await self.data_client.upload_dataframe(dataframe)

        (table,), _ = mock_upload.await_args
        self.assertNotIn(b"pandas", table.schema.metadata or {})
        self.assertTrue(pa.types.is_string(table.schema.field("col").type))

    async def test_download_table(self) -> None:
        """Test downloading tabular data using pyarrow."""
        get_object_response = load_test_data("get_object.json")
        object_id = UUID(int=2)
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(get_object_response)),
            mock.patch("evo.common.io.download.HTTPSource", autospec=True) as mock_source,
        ):
            mock_table_info = {
                "data": "0000000000000000000000000000000000000000000000000000000000000001",
                "length": 1,
                "width": 3,
                "data_type": "float64",
            }
            mock_data_id: str = mock_table_info["data"]
            expected_filename = self.data_client.cache_location / mock_data_id
            sample_table, payload_bytes = get_sample_table_and_bytes(
                KnownTableFormat.from_table_info(mock_table_info), 1
            )

            async def _mock_download_file_side_effect(*args, **kwargs):
                expected_download_url = get_object_response["links"]["data"][1]["download_url"]
                actual_download_url = await kwargs["url_generator"]()
                self.assertEqual(expected_filename, kwargs["filename"])
                self.assertEqual(expected_download_url, actual_download_url)
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIs(NoFeedback, kwargs["fb"])
                expected_filename.write_bytes(payload_bytes)

            mock_source.download_file.side_effect = _mock_download_file_side_effect
            actual_table = await self.data_client.download_table(object_id, None, mock_table_info)

        mock_source.download_file.assert_called_once()
        self.assert_request_made(
            method=RequestMethod.GET,
            path=f"{self.base_path}/objects/{object_id}",
            headers={"Accept": "application/json", "Accept-Encoding": "gzip"},
        )
        self.assertEqual(sample_table, actual_table)

    async def test_download_tables_prepares_data_once(self) -> None:
        """Test that downloading multiple tables prepares all data with one metadata request."""
        object_id = UUID(int=2)
        data_id_1 = "0000000000000000000000000000000000000000000000000000000000000001"
        data_id_2 = "0000000000000000000000000000000000000000000000000000000000000002"
        table_info_1 = {"data": data_id_1, "length": 1, "width": 1, "data_type": "float64"}
        table_info_2 = {"data": data_id_2, "length": 1, "width": 1, "data_type": "float64"}
        download_1 = mock.Mock()
        download_1.name = data_id_1
        download_2 = mock.Mock()
        download_2.name = data_id_2
        table_1 = pa.table({"value": [1.0]})
        table_2 = pa.table({"value": [2.0]})

        async def download_side_effect(_download, table_info, _fb):
            return table_1 if table_info is table_info_1 else table_2

        with (
            mock.patch.object(self.data_client, "_prepare_data_downloads", new_callable=mock.AsyncMock) as prepare,
            mock.patch.object(
                self.data_client, "_download_prepared_table", new_callable=mock.AsyncMock
            ) as download_table,
        ):
            prepare.return_value = {data_id_1: download_1, data_id_2: download_2}
            download_table.side_effect = download_side_effect
            actual_tables = await self.data_client.download_tables(
                object_id, None, [table_info_1, table_info_1, table_info_2]
            )

        prepare.assert_awaited_once_with(object_id, None, [data_id_1, data_id_2])
        self.assertEqual({data_id_1: table_1, data_id_2: table_2}, actual_tables)
        self.assertEqual(2, download_table.await_count)

    async def test_download_tables_with_no_table_infos(self) -> None:
        """Test that downloading no tables does not prepare any downloads."""
        with mock.patch.object(self.data_client, "_prepare_data_downloads", new_callable=mock.AsyncMock) as prepare:
            actual_tables = await self.data_client.download_tables(UUID(int=2), None, [])

        prepare.assert_not_awaited()
        self.assertEqual({}, actual_tables)

    async def test_download_dataframe(self) -> None:
        """Test downloading tabular data using pandas."""
        get_object_response = load_test_data("get_object.json")
        object_id = UUID(int=2)
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(get_object_response)),
            mock.patch("evo.common.io.download.HTTPSource", autospec=True) as mock_source,
        ):
            mock_table_info = {
                "data": "0000000000000000000000000000000000000000000000000000000000000001",
                "length": 1,
                "width": 3,
                "data_type": "float64",
            }
            mock_data_id: str = mock_table_info["data"]
            expected_filename = self.data_client.cache_location / mock_data_id
            sample_table, payload_bytes = get_sample_table_and_bytes(
                KnownTableFormat.from_table_info(mock_table_info), 1
            )

            async def _mock_download_file_side_effect(*args, **kwargs):
                expected_download_url = get_object_response["links"]["data"][1]["download_url"]
                actual_download_url = await kwargs["url_generator"]()
                self.assertEqual(expected_filename, kwargs["filename"])
                self.assertEqual(expected_download_url, actual_download_url)
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIs(NoFeedback, kwargs["fb"])
                expected_filename.write_bytes(payload_bytes)

            mock_source.download_file.side_effect = _mock_download_file_side_effect
            actual_dataframe = await self.data_client.download_dataframe(object_id, None, mock_table_info)

        mock_source.download_file.assert_called_once()
        self.assert_request_made(
            method=RequestMethod.GET,
            path=f"{self.base_path}/objects/{object_id}",
            headers={"Accept": "application/json", "Accept-Encoding": "gzip"},
        )
        assert_frame_equal(sample_table.to_pandas(), actual_dataframe)

    async def test_download_dataframe_optional(self) -> None:
        """Test download dataframe is not available if pandas is not installed."""
        with UnloadModule("evo.objects.utils.data"), NoImport("pandas"):
            from evo.objects.utils.data import ObjectDataClient

            client = ObjectDataClient(environment=self.environment, connector=self.connector, cache=self.cache)
            self.assertFalse(
                any(
                    (
                        hasattr(ObjectDataClient, "download_dataframe"),
                        hasattr(client, "download_dataframe"),
                    )
                ),
                "download_dataframe should not be available if pandas is missing",
            )

    async def test_download_table_already_downloaded(self) -> None:
        """Test downloading tabular data using pyarrow or pandas when the table is already downloaded."""
        get_object_response = load_test_data("get_object.json")
        object_id = UUID(int=2)
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(get_object_response)),
            mock.patch("evo.common.io.download.HTTPSource", autospec=True) as mock_source,
        ):
            mock_table_info = {
                "data": "0000000000000000000000000000000000000000000000000000000000000001",
                "length": 1,
                "width": 3,
                "data_type": "float64",
            }
            mock_data_id: str = mock_table_info["data"]
            expected_filename = self.data_client.cache_location / mock_data_id
            sample_table, payload_bytes = get_sample_table_and_bytes(
                KnownTableFormat.from_table_info(mock_table_info), 1
            )

            async def _mock_download_file_side_effect(*args, **kwargs):
                expected_download_url = get_object_response["links"]["data"][1]["download_url"]
                actual_download_url = await kwargs["url_generator"]()
                self.assertEqual(expected_filename, kwargs["filename"])
                self.assertEqual(expected_download_url, actual_download_url)
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIs(NoFeedback, kwargs["fb"])

            mock_source.download_file.side_effect = _mock_download_file_side_effect

            expected_filename.write_bytes(payload_bytes)
            actual_table = await self.data_client.download_table(object_id, None, mock_table_info)

        mock_source.download_file.assert_not_called()
        # the object metadata is still requested to get the initial download URL and check permissions.
        self.assert_request_made(
            method=RequestMethod.GET,
            path=f"{self.base_path}/objects/{object_id}",
            headers={"Accept": "application/json", "Accept-Encoding": "gzip"},
        )
        self.transport.request.assert_called_once()  # Ensure no other requests were made.
        self.assertEqual(sample_table, actual_table)

    async def test_download_dataframe_already_downloaded(self) -> None:
        """Test downloading tabular data using pandas when the table is already downloaded."""
        get_object_response = load_test_data("get_object.json")
        object_id = UUID(int=2)
        with (
            self.transport.set_http_response(status_code=200, content=json.dumps(get_object_response)),
            mock.patch("evo.common.io.download.HTTPSource", autospec=True) as mock_source,
        ):
            mock_table_info = {
                "data": "0000000000000000000000000000000000000000000000000000000000000001",
                "length": 1,
                "width": 3,
                "data_type": "float64",
            }
            mock_data_id: str = mock_table_info["data"]
            expected_filename = self.data_client.cache_location / mock_data_id
            sample_table, payload_bytes = get_sample_table_and_bytes(
                KnownTableFormat.from_table_info(mock_table_info), 1
            )

            async def _mock_download_file_side_effect(*args, **kwargs):
                expected_download_url = get_object_response["links"]["data"][1]["download_url"]
                actual_download_url = await kwargs["url_generator"]()
                self.assertEqual(expected_filename, kwargs["filename"])
                self.assertEqual(expected_download_url, actual_download_url)
                self.assertIs(self.transport, kwargs["transport"])
                self.assertIs(NoFeedback, kwargs["fb"])

            mock_source.download_file.side_effect = _mock_download_file_side_effect

            expected_filename.write_bytes(payload_bytes)
            actual_dataframe = await self.data_client.download_dataframe(object_id, None, mock_table_info)

        mock_source.download_file.assert_not_called()
        # the object metadata is still requested to get the initial download URL and check permissions.
        self.assert_request_made(
            method=RequestMethod.GET,
            path=f"{self.base_path}/objects/{object_id}",
            headers={"Accept": "application/json", "Accept-Encoding": "gzip"},
        )
        self.transport.request.assert_called_once()  # Ensure no other requests were made.
        assert_frame_equal(sample_table.to_pandas(), actual_dataframe)
