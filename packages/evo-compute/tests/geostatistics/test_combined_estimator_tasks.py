"""Tests for the combined estimator service contract and typed inputs."""

from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, patch

from evo.objects import ObjectReference
from evo.objects.typed import BlockModelAttribute, BlockModelPendingAttribute
from pydantic import ValidationError

from evo.compute.tasks import (
    CombinedEstimatorResult,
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
from evo.compute.tasks.geostatistics.combined_estimator import (
    CombinedEstimatorParameters,
    CombinedEstimatorResultModel,
    CombinedEstimatorRunner,
    CombinedEstimatorTargetResult,
    DomainEstimator,
    MultiPassEstimator,
)
from evo.compute.tasks.geostatistics.kriging import KrigingDiagnostics
from evo.compute.tasks.geostatistics.multi_pass_estimation import (
    EstimationPass,
    IDWPassParameters,
    KNNPassParameters,
    KrigingPassParameters,
)

from .test_kriging_tasks import BLOCKMODEL_URL, GRID_URL, POINTSET_URL, VARIOGRAM_URL, _create_mock_source_attribute


def _domain_filter(*values: str) -> Filter:
    return Filter(where=FilterCondition(attribute="domain", operator="in", values=list(values)))


class TestCombinedEstimatorParameters(TestCase):
    def setUp(self):
        self.source = Source(object=POINTSET_URL, attribute="locations.attributes[?name=='grade']")
        self.search = SearchNeighborhood(ellipsoid=Ellipsoid(ranges=EllipsoidRanges(100, 50, 25)), max_samples=16)
        self.kriging = KrigingPassParameters(source=self.source, search=self.search, variogram=VARIOGRAM_URL)
        self.idw = IDWPassParameters(source=self.source, search=self.search, power=2)
        self.knn = KNNPassParameters(source=self.source, search=self.search)

    def make_params(self, **kwargs):
        return CombinedEstimatorParameters(
            **{
                "name": "Combined grade",
                "target": Target.new_attribute(GRID_URL, "grade"),
                "estimated_by": "grade_estimator",
                "estimators": [DomainEstimator(name="ore", filter=_domain_filter("ore"), parameters=self.kriging)],
                **kwargs,
            }
        )

    def test_service_payload(self):
        params = self.make_params(
            pass_index="grade_pass",
            target_filter=Filter(where=FilterCondition(attribute="mined", operator="equal", threshold=0)),
            diagnostics=KrigingDiagnostics(kriging_variance=True),
            estimators=[
                DomainEstimator(
                    name="ore",
                    filter=_domain_filter("ore"),
                    parameters=[
                        EstimationPass(name="Kriging", parameters=self.kriging),
                        EstimationPass(name="IDW", parameters=self.idw),
                    ],
                ),
                DomainEstimator(name="waste", filter=_domain_filter("waste"), parameters=self.knn),
                DomainEstimator(name="everything else", parameters=self.idw),
            ],
        )
        payload = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(set(payload), {"name", "target", "estimators"})
        target = payload["target"]
        self.assertEqual(set(target), {"object", "attribute", "estimated_by", "pass_index", "filter", "diagnostics"})
        self.assertEqual(target["estimated_by"], {"operation": "create", "name": "grade_estimator"})
        self.assertEqual(target["pass_index"], {"operation": "create", "name": "grade_pass"})
        self.assertEqual(target["filter"]["where"]["threshold"], 0)
        self.assertEqual(target["diagnostics"]["kriging_variance"]["name"], "KV")
        self.assertNotIn("update_mode", target)

        ore, waste, rest = payload["estimators"]
        self.assertEqual(ore["name"], "ore")
        self.assertEqual(ore["filter"]["where"]["values"], ["ore"])
        self.assertEqual(ore["parameters"]["type"], "multi-pass")
        self.assertEqual([p["parameters"]["type"] for p in ore["parameters"]["passes"]], ["kriging", "idw"])
        self.assertEqual(ore["parameters"]["passes"][0]["parameters"]["kriging_method"], {"type": "ordinary"})
        self.assertEqual(waste["parameters"]["type"], "knn")
        self.assertIn("neighborhood", waste["parameters"])
        self.assertEqual(set(rest), {"name", "parameters"})

    def test_optional_pass_index_is_omitted(self):
        payload = self.make_params().model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertNotIn("pass_index", payload["target"])
        self.assertEqual(payload["estimators"][0]["parameters"]["type"], "kriging")

    def test_runner_registration(self):
        self.assertIs(TaskRegistry().get_runner_for_params(self.make_params()), CombinedEstimatorRunner)
        self.assertEqual(
            (CombinedEstimatorRunner.topic, CombinedEstimatorRunner.task), ("geostatistics", "combined-estimator")
        )

    def test_invalid_names_and_estimators(self):
        same_passes = [EstimationPass(name="same", parameters=self.idw)] * 2
        for changes in (
            {"name": " "},
            {"estimators": []},
            {"estimators": [DomainEstimator(name="a", parameters=self.idw)] * 2},
            {"estimators": [{"name": " ", "parameters": self.idw}]},
            {"estimators": [{"name": "a", "parameters": []}]},
            {"estimators": [{"name": "a", "parameters": same_passes}]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.make_params(**changes)

    def test_estimated_by_is_required(self):
        with self.assertRaises(ValidationError):
            CombinedEstimatorParameters(
                name="Combined grade",
                target=Target.new_attribute(GRID_URL, "grade"),
                estimators=[DomainEstimator(name="ore", parameters=self.idw)],
            )

    def test_diagnostics_require_a_kriging_domain(self):
        diagnostics = KrigingDiagnostics(kriging_variance=True)
        with self.assertRaises(ValidationError):
            self.make_params(diagnostics=diagnostics, estimators=[DomainEstimator(name="a", parameters=self.idw)])
        multi_pass = MultiPassEstimator(passes=[EstimationPass(name="Kriging", parameters=self.kriging)])
        self.make_params(diagnostics=diagnostics, estimators=[DomainEstimator(name="a", parameters=multi_pass)])

    def test_colliding_outputs(self):
        for changes in (
            {"estimated_by": "grade"},
            {"pass_index": "grade_estimator"},
            {"diagnostics": KrigingDiagnostics(num_samples="grade_estimator")},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.make_params(**changes)

    def test_typed_output_attribute_types(self):
        for estimated_by, pass_index in (
            (_create_mock_source_attribute("by", "by", GRID_URL, attribute_type="scalar"), None),
            (_create_mock_source_attribute("by", "by", POINTSET_URL, attribute_type="category"), None),
            ("by", _create_mock_source_attribute("pass", "pass", GRID_URL, attribute_type="category")),
        ):
            with self.subTest(estimated_by=estimated_by, pass_index=pass_index), self.assertRaises(ValidationError):
                self.make_params(estimated_by=estimated_by, pass_index=pass_index)

    def test_block_model_outputs(self):
        block_model = MagicMock()
        block_model.metadata.url = ObjectReference(BLOCKMODEL_URL)
        params = self.make_params(
            target=BlockModelPendingAttribute(obj=block_model, name="estimate"),
            estimated_by=BlockModelAttribute(obj=block_model, name="by", attribute_type="Utf8"),
            pass_index=BlockModelAttribute(obj=block_model, name="pass", attribute_type="Int32"),
            estimators=[
                DomainEstimator(
                    name="ore",
                    filter=Filter(
                        where=FilterCondition(
                            attribute=BlockModelAttribute(obj=block_model, name="GM", attribute_type="Utf8"),
                            operator="in",
                            values=["LMS1"],
                        )
                    ),
                    parameters=self.kriging,
                )
            ],
        )
        payload = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(payload["target"]["object"], BLOCKMODEL_URL)
        self.assertEqual(
            payload["target"]["estimated_by"], {"operation": "update", "reference": "attributes[?name=='by']"}
        )
        self.assertEqual(payload["target"]["pass_index"]["reference"], "attributes[?name=='pass']")
        self.assertEqual(payload["estimators"][0]["filter"]["where"]["attribute"], "attributes[?name=='GM']")


class TestCombinedEstimatorResult(IsolatedAsyncioTestCase):
    def setUp(self):
        self.context = MagicMock()
        self.model = CombinedEstimatorResultModel(
            message="Combined estimation completed.",
            target=CombinedEstimatorTargetResult(
                reference=GRID_URL,
                name="Grid",
                schema_id="s",
                attribute={"reference": "grade-key", "name": "grade"},
                estimated_by={"reference": "by-key", "name": "grade_estimator"},
                pass_index={"reference": "pass-key", "name": "grade_pass"},
                diagnostics={"kriging_variance": {"reference": "kv-key", "name": "KV"}},
            ),
        )

    def test_result_properties(self):
        result = CombinedEstimatorResult(self.context, self.model)
        self.assertFalse(result.skipped)
        self.assertEqual(result.attribute_name, "grade")
        self.assertEqual(result.estimated_by.name, "grade_estimator")
        self.assertEqual(result.pass_index.name, "grade_pass")
        self.assertEqual(result.diagnostics["kriging_variance"].name, "KV")
        self.assertIn("Estimated by: grade_estimator", str(result))

    def test_skipped_result(self):
        model = CombinedEstimatorResultModel.model_validate(
            {
                "message": "Combined estimation skipped: all target domains are empty.",
                "target": {
                    "reference": GRID_URL,
                    "name": "Grid",
                    "schema_id": "s",
                    "attribute": None,
                    "estimated_by": None,
                    "pass_index": None,
                    "diagnostics": None,
                },
            }
        )
        result = CombinedEstimatorResult(self.context, model)
        self.assertTrue(result.skipped)
        self.assertIsNone(result.attribute_name)
        self.assertIsNone(result.estimated_by)
        self.assertNotIn("Attribute", str(result))

    async def test_run_submits_one_job_with_all_domains(self):
        search = SearchNeighborhood(ellipsoid=Ellipsoid(ranges=EllipsoidRanges(100, 50, 25)), max_samples=16)
        knn = KNNPassParameters(source=Source(object=POINTSET_URL, attribute="grade"), search=search)
        params = CombinedEstimatorParameters(
            name="Combined grade",
            target=Target.new_attribute(GRID_URL, "grade"),
            estimated_by="grade_estimator",
            estimators=[
                DomainEstimator(name="ore", filter=_domain_filter("ore"), parameters=knn),
                DomainEstimator(name="waste", filter=_domain_filter("waste"), parameters=knn),
            ],
        )
        job = AsyncMock()
        job.wait_for_results.return_value = self.model
        with patch(
            "evo.compute.tasks.common.runner.JobClient.submit", new_callable=AsyncMock, return_value=job
        ) as submit:
            result = await run(self.context, params, preview=True)
        self.assertIsInstance(result, CombinedEstimatorResult)
        submit.assert_awaited_once_with(
            connector=self.context.get_connector.return_value,
            org_id=self.context.get_org_id.return_value,
            topic="geostatistics",
            task="combined-estimator",
            preview=True,
            parameters=params.model_dump(mode="json", by_alias=True, exclude_none=True),
            result_type=CombinedEstimatorResultModel,
        )
