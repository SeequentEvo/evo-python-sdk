"""Tests for the multi-pass estimation service contract and typed inputs."""

from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
from evo.objects import ObjectReference
from evo.objects.typed import BaseObject, BlockModel, BlockModelAttribute, BlockModelPendingAttribute
from pydantic import ValidationError

from evo.compute.tasks import (
    Ellipsoid,
    EllipsoidRanges,
    Filter,
    FilterCondition,
    SearchNeighborhood,
    Source,
    Target,
    run,
)
from evo.compute.tasks.common.runner import TaskRegistry
from evo.compute.tasks.geostatistics.kriging import BlockDiscretization, KrigingDiagnostics
from evo.compute.tasks.geostatistics.multi_pass_estimation import (
    EstimationPass,
    IDWPassParameters,
    KNNPassParameters,
    KrigingPassParameters,
    MultiPassParameters,
    MultiPassResult,
    MultiPassResultModel,
    MultiPassRunner,
    MultiPassTargetResult,
)

from .test_kriging_tasks import (
    BLOCKMODEL_URL,
    GRID_URL,
    POINTSET_URL,
    VARIOGRAM_URL,
    _create_mock_source_attribute,
    _create_pending_attribute,
)


class TestMultiPassParameters(TestCase):
    def setUp(self):
        self.source = Source(object=POINTSET_URL, attribute="locations.attributes[?name=='grade']")
        self.search = SearchNeighborhood(
            ellipsoid=Ellipsoid(ranges=EllipsoidRanges(major=100, semi_major=50, minor=25)), max_samples=16
        )
        self.kriging = KrigingPassParameters(
            source=self.source,
            search=self.search,
            variogram=VARIOGRAM_URL,
            block_discretisation=BlockDiscretization(nx=2),
        )

    def make_params(self, **kwargs):
        return MultiPassParameters(
            **{
                "name": "Grade estimation",
                "target": Target.new_attribute(GRID_URL, "grade"),
                "pass_index": "grade_pass",
                "passes": [EstimationPass(name="Kriging", parameters=self.kriging)],
                **kwargs,
            }
        )

    def test_service_payload(self):
        params = self.make_params(
            passes=[
                EstimationPass(name="Kriging", parameters=self.kriging),
                EstimationPass(
                    name="IDW", parameters=IDWPassParameters(source=self.source, search=self.search, power=2)
                ),
                EstimationPass(name="KNN", parameters=KNNPassParameters(source=self.source, search=self.search)),
            ],
            diagnostics=KrigingDiagnostics(kriging_variance=True),
        )
        payload = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(set(payload), {"name", "target", "passes"})
        self.assertEqual(payload["target"]["pass_index"], {"operation": "create", "name": "grade_pass"})
        self.assertEqual(payload["target"]["diagnostics"]["kriging_variance"]["name"], "KV")
        self.assertEqual(payload["target"]["update_mode"], "auto")
        settings = payload["passes"][0]["parameters"]
        self.assertEqual(settings["kriging_method"], {"type": "ordinary"})
        self.assertEqual(settings["block_discretization"], {"nx": 2, "ny": 1, "nz": 1})
        self.assertIn("neighborhood", settings)
        self.assertNotIn("target", settings)
        self.assertEqual([entry["parameters"]["type"] for entry in payload["passes"]], ["kriging", "idw", "knn"])

    def test_runner_registration(self):
        self.assertIs(TaskRegistry().get_runner_for_params(self.make_params()), MultiPassRunner)
        self.assertEqual(MultiPassRunner.task, "multi-pass-estimation")

    def test_invalid_names_and_empty_passes(self):
        for changes in (
            {"name": " "},
            {"passes": []},
            {
                "passes": [
                    EstimationPass(name="same", parameters=self.kriging),
                    EstimationPass(name="same", parameters=self.kriging),
                ]
            },
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.make_params(**changes)

    def test_colliding_outputs(self):
        for changes in ({"pass_index": "grade"}, {"diagnostics": KrigingDiagnostics(num_samples="grade_pass")}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.make_params(**changes)

    def test_positive_finite_idw_power(self):
        for power in (0, -1, float("nan"), float("inf")):
            with self.subTest(power=power), self.assertRaises(ValidationError):
                IDWPassParameters(source=self.source, search=self.search, power=power)

    def test_pass_cannot_override_target(self):
        with self.assertRaises(ValidationError):
            KrigingPassParameters(**{**self.kriging.model_dump(), "target": Target.new_attribute(GRID_URL, "other")})

    def test_typed_source_target_variogram_and_pass_index(self):
        source = _create_mock_source_attribute("grade", "grade-key", POINTSET_URL, "locations.attributes")
        grid = MagicMock()
        grid.metadata.url = ObjectReference(GRID_URL)
        variogram = MagicMock(spec=BaseObject)
        variogram.metadata.url = ObjectReference(VARIOGRAM_URL)
        params = self.make_params(
            target=_create_pending_attribute("estimate", grid),
            pass_index=_create_pending_attribute("pass", grid),
            passes=[
                EstimationPass(
                    name="Kriging",
                    parameters=KrigingPassParameters(
                        source=source,
                        search=self.search,
                        variogram=variogram,
                    ),
                )
            ],
        )
        payload = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(payload["target"]["attribute"]["name"], "estimate")
        self.assertEqual(payload["target"]["pass_index"]["name"], "pass")
        self.assertEqual(
            payload["passes"][0]["parameters"]["source"]["attribute"], "locations.attributes[?key=='grade-key']"
        )
        self.assertEqual(payload["passes"][0]["parameters"]["variogram"], VARIOGRAM_URL)

    def test_block_model_attributes(self):
        block_model = MagicMock()
        block_model.metadata.url = ObjectReference(BLOCKMODEL_URL)
        params = self.make_params(
            target=BlockModelPendingAttribute(obj=block_model, name="estimate"),
            pass_index=BlockModelAttribute(obj=block_model, name="pass", attribute_type="Int32"),
        )
        payload = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(payload["target"]["object"], BLOCKMODEL_URL)
        self.assertEqual(
            payload["target"]["pass_index"], {"operation": "update", "reference": "attributes[?name=='pass']"}
        )

    def test_invalid_pass_index_attribute(self):
        for object_url, attribute_type in ((POINTSET_URL, "integer"), (GRID_URL, "scalar")):
            with self.subTest(object_url=object_url, attribute_type=attribute_type), self.assertRaises(ValidationError):
                self.make_params(
                    pass_index=_create_mock_source_attribute("pass", "key", object_url, attribute_type=attribute_type)
                )

    def test_diagnostics_from_other_object_are_rejected(self):
        with self.assertRaises(ValidationError):
            self.make_params(
                diagnostics=KrigingDiagnostics(
                    num_samples=_create_mock_source_attribute("NS", "ns", POINTSET_URL, attribute_type="integer"),
                )
            )

    def test_update_output_collision(self):
        attr = _create_mock_source_attribute("estimate", "key", GRID_URL, attribute_type="integer")
        with self.assertRaises(ValidationError):
            self.make_params(target=attr, pass_index=attr)

    def test_filters_and_update_mode(self):
        source_filter = Filter(where=FilterCondition(attribute="grade", operator="greater_than", threshold=0))
        target_filter = Filter(where=FilterCondition(attribute="domain", operator="in", values=["ore"]))
        for method in (
            self.kriging,
            IDWPassParameters(source=self.source, search=self.search, power=2),
            KNNPassParameters(source=self.source, search=self.search),
        ):
            method.source_filter = source_filter
            params = self.make_params(
                passes=[EstimationPass(name="filtered", parameters=method)],
                target_filter=target_filter,
                update_mode="merge",
            )
            payload = params.model_dump(mode="json", by_alias=True, exclude_none=True)
            self.assertEqual(payload["target"]["filter"]["where"]["values"], ["ore"])
            self.assertEqual(payload["target"]["update_mode"], "merge")
            settings = payload["passes"][0]["parameters"]
            self.assertEqual(settings["source"]["filter"]["where"]["threshold"], 0)
            self.assertNotIn("source_filter", settings)
            self.assertNotIn("target_filter", payload)


class TestMultiPassResult(IsolatedAsyncioTestCase):
    def setUp(self):
        self.context = MagicMock()
        self.model = MultiPassResultModel(
            message="Estimation complete",
            target=MultiPassTargetResult(
                reference=GRID_URL,
                name="Grid",
                schema_id="s",
                attribute={"reference": "grade-key", "name": "grade"},
                pass_index={"reference": "pass-key", "name": "grade_pass"},
                diagnostics={"kriging_variance": {"reference": "kv-key", "name": "KV"}},
            ),
        )
        self.result = MultiPassResult(self.context, self.model)

    async def test_result_properties_and_target_loading(self):
        self.assertEqual(self.result.attribute_name, "grade")
        self.assertEqual(self.result.pass_index.name, "grade_pass")
        self.assertEqual(self.result.diagnostics["kriging_variance"].name, "KV")
        self.assertEqual(self.result.target_reference, GRID_URL)
        self.assertIn("Multi-Pass Estimation", str(self.result))
        with patch("evo.compute.tasks.geostatistics.kriging.object_from_reference", new_callable=AsyncMock) as load:
            self.assertIs(await self.result.get_target_object(), load.return_value)
            load.assert_awaited_once_with(self.context, GRID_URL)

    async def test_dataframe_spatial_object(self):
        target = MagicMock()
        target.to_dataframe = AsyncMock(return_value=pd.DataFrame({"grade": [1.0]}))
        with patch.object(self.result, "get_target_object", new_callable=AsyncMock, return_value=target):
            frame = await self.result.to_dataframe("grade", "grade_pass")
        self.assertEqual(frame["grade"][0], 1.0)
        target.to_dataframe.assert_awaited_once_with("grade", "grade_pass")

    async def test_dataframe_block_model(self):
        for columns in ((), ("grade", "grade_pass")):
            with self.subTest(columns=columns):
                target = MagicMock(spec=BlockModel)
                target.to_dataframe = AsyncMock(return_value=pd.DataFrame({"grade": [1.0]}))
                with patch.object(self.result, "get_target_object", new_callable=AsyncMock, return_value=target):
                    frame = await self.result.to_dataframe(*columns)
                self.assertEqual(frame["grade"][0], 1.0)
                target.to_dataframe.assert_awaited_once_with(columns=list(columns) if columns else None)

    async def test_run_submits_one_job_with_all_passes(self):
        search = SearchNeighborhood(
            ellipsoid=Ellipsoid(ranges=EllipsoidRanges(major=100, semi_major=50, minor=25)), max_samples=16
        )
        params = MultiPassParameters(
            name="Grade estimation",
            target=Target.new_attribute(GRID_URL, "grade"),
            pass_index="grade_pass",
            passes=[
                EstimationPass(
                    name="KNN",
                    parameters=KNNPassParameters(
                        source=Source(object=POINTSET_URL, attribute="grade"),
                        search=search,
                    ),
                )
            ],
        )
        job = AsyncMock()
        job.wait_for_results.return_value = self.model
        with patch(
            "evo.compute.tasks.common.runner.JobClient.submit", new_callable=AsyncMock, return_value=job
        ) as submit:
            result = await run(self.context, params, preview=True)
        self.assertIsInstance(result, MultiPassResult)
        submit.assert_awaited_once_with(
            connector=self.context.get_connector.return_value,
            org_id=self.context.get_org_id.return_value,
            topic="geostatistics",
            task="multi-pass-estimation",
            preview=True,
            parameters=params.model_dump(mode="json", by_alias=True, exclude_none=True),
            result_type=MultiPassResultModel,
        )
