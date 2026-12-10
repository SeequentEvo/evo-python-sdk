#  Copyright © 2026 Bentley Systems, Incorporated
#  Licensed under the Apache License, Version 2.0 (the "License")

"""Tests for conditioned simulator (consim) task parameter handling."""

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from evo.objects import ObjectReference
from evo.objects.typed.attributes import Attribute, BlockModelAttribute, PendingAttribute
from pydantic import ValidationError

from evo.compute.tasks import SearchNeighborhood, SimpleSearchNeighborhood
from evo.compute.tasks.common import (
    AllOfFilter,
    CreateAttribute,
    Ellipsoid,
    EllipsoidRanges,
    Filter,
    FilterCondition,
)
from evo.compute.tasks.common.results import TaskAttribute
from evo.compute.tasks.common.runner import TaskRegistry
from evo.compute.tasks.geostatistics.conditioned_simulator import (
    BlockDiscretization,
    ConSimCutoffAttribute,
    ConSimLinks,
    ConSimLossCalculation,
    ConSimMaterialCategory,
    ConSimParameters,
    ConSimResult,
    ConSimResultModel,
    ConSimRunner,
    ConSimSummaryAttributes,
    ConSimTargetResult,
    ConSimValidationSummary,
    DistributionParams,
    LowerTailParams,
    ReportContext,
    ReportMeanThresholds,
    TailExtrapolationParams,
    UpperTailParams,
    ValidationReportContextItem,
)

# ---------------------------------------------------------------------------
_BASE = "https://hub.test.evo.bentley.com"
_ORG = "00000000-0000-0000-0000-000000000001"
_WS = "00000000-0000-0000-0000-000000000002"


def _obj_url(obj_id: str = "00000000-0000-0000-0000-000000000003") -> str:
    return f"{_BASE}/geoscience-object/orgs/{_ORG}/workspaces/{_WS}/objects/{obj_id}"


POINTSET_URL = _obj_url("00000000-0000-0000-0000-000000000010")
GRID_URL = _obj_url("00000000-0000-0000-0000-000000000020")
VARIOGRAM_URL = _obj_url("00000000-0000-0000-0000-000000000030")


def _search() -> SearchNeighborhood:
    return SearchNeighborhood(
        ellipsoid=Ellipsoid(ranges=EllipsoidRanges(major=300, semi_major=200, minor=100)),
        max_samples=24,
    )


def _params(**kwargs) -> ConSimParameters:
    defaults = dict(
        source_object=POINTSET_URL,
        source_attribute="locations.attributes[?name=='grade']",
        target_object=GRID_URL,
        neighborhood=_search(),
        variogram_model=VARIOGRAM_URL,
    )
    defaults.update(kwargs)
    return ConSimParameters(**defaults)


def _dump(params: ConSimParameters) -> dict:
    return params.model_dump(mode="json", by_alias=True, exclude_none=True)


def _make_result_model() -> ConSimResultModel:
    return ConSimResultModel(
        target=ConSimTargetResult(
            reference=GRID_URL,
            name="SimGrid",
            schema_id="/objects/regular-3d-grid/1.3.0/regular-3d-grid.schema.json",
            summary_attributes=ConSimSummaryAttributes(
                mean=TaskAttribute(reference="ref_mean", name="sim_mean"),
                variance=TaskAttribute(reference="ref_var", name="sim_var"),
                min=TaskAttribute(reference="ref_min", name="sim_min"),
                max=TaskAttribute(reference="ref_max", name="sim_max"),
            ),
        ),
        links=ConSimLinks(),
    )


# ---------------------------------------------------------------------------
class TestConSimRegistration(unittest.TestCase):
    def test_registered(self):
        runner_cls = TaskRegistry().get_runner(ConSimParameters)
        self.assertIs(runner_cls, ConSimRunner)

    def test_topic_and_task(self):
        self.assertEqual(ConSimRunner.topic, "geostatistics")
        self.assertEqual(ConSimRunner.task, "consim")

    def test_runner_types(self):
        self.assertIs(ConSimRunner.params_type, ConSimParameters)
        self.assertIs(ConSimRunner.result_model_type, ConSimResultModel)
        self.assertIs(ConSimRunner.result_type, ConSimResult)


# ---------------------------------------------------------------------------
class TestBlockDiscretization(unittest.TestCase):
    def test_defaults(self):
        bd = BlockDiscretization()
        self.assertEqual(bd.nx, 1)
        self.assertEqual(bd.ny, 1)
        self.assertEqual(bd.nz, 1)

    def test_custom(self):
        bd = BlockDiscretization(nx=3, ny=3, nz=2)
        d = bd.model_dump(mode="json")
        self.assertEqual(d["nx"], 3)
        self.assertEqual(d["nz"], 2)


# ---------------------------------------------------------------------------
class TestConSimParametersSerialization(unittest.TestCase):
    def test_basic(self):
        d = _dump(_params())
        self.assertEqual(d["source_object"], POINTSET_URL)
        self.assertEqual(d["source_attribute"], "locations.attributes[?name=='grade']")
        self.assertEqual(d["target_object"], GRID_URL)
        self.assertEqual(d["variogram_model"], VARIOGRAM_URL)

    def test_defaults(self):
        d = _dump(_params())
        self.assertEqual(d["kriging_method"], "simple")
        self.assertEqual(d["number_of_lines"], 500)
        self.assertEqual(d["number_of_simulations"], 1)
        self.assertEqual(d["random_seed"], 38239342)
        self.assertEqual(d["number_of_simulations_to_save"], 1)
        self.assertFalse(d["perform_validation"])

        d10 = _dump(_params(number_of_simulations=10))
        self.assertEqual(d10["number_of_simulations_to_save"], 5)

    def test_block_discretization_default(self):
        d = _dump(_params())
        self.assertEqual(d["block_discretization"]["nx"], 1)

    def test_search_limits_are_refused(self):
        self.assertIs(type(_params().neighborhood), SimpleSearchNeighborhood)
        ellipsoid = Ellipsoid(ranges=EllipsoidRanges(major=300, semi_major=200, minor=100))
        for kwargs, expected in [
            ({"max_samples_per_drillhole": 3}, "does not support max_samples_per_drillhole"),
            ({"max_drillholes": 4}, "does not support max_drillholes"),
            ({"min_drillholes": 2}, "does not support min_drillholes"),
            (
                {"max_samples_per_drillhole": 2, "drillhole_limit_scope": "octant"},
                "does not support max_samples_per_drillhole, drillhole_limit_scope",
            ),
        ]:
            with self.subTest(**kwargs), self.assertRaisesRegex(ValidationError, expected):
                _params(neighborhood=SearchNeighborhood(ellipsoid=ellipsoid, max_samples=24, **kwargs))

    def test_custom_simulations(self):
        d = _dump(_params(number_of_simulations=10, number_of_simulations_to_save=3))
        self.assertEqual(d["number_of_simulations"], 10)
        self.assertEqual(d["number_of_simulations_to_save"], 3)

    def test_distribution_params(self):
        params = _params(
            distribution=DistributionParams(
                tail_extrapolation=TailExtrapolationParams(
                    upper=UpperTailParams(power=0.5, max=100.0),
                ),
            ),
        )
        d = _dump(params)
        self.assertEqual(d["distribution"]["tail_extrapolation"]["upper"]["power"], 0.5)

    def test_distribution_without_tail_extrapolation_omits_key(self):
        d = _dump(_params(distribution=DistributionParams(weights="declustering_weights")))
        self.assertEqual(d["distribution"], {"weights": "declustering_weights"})

    def test_tail_extrapolation_without_lower_omits_key(self):
        params = _params(
            distribution=DistributionParams(
                tail_extrapolation=TailExtrapolationParams(upper=UpperTailParams(power=0.5, max=100.0)),
            ),
        )
        d = _dump(params)
        self.assertEqual(d["distribution"]["tail_extrapolation"], {"upper": {"power": 0.5, "max": 100.0}})

    def test_tail_extrapolation_with_lower(self):
        params = _params(
            distribution=DistributionParams(
                tail_extrapolation=TailExtrapolationParams(
                    upper=UpperTailParams(power=0.5, max=100.0),
                    lower=LowerTailParams(power=0.3, min=0.0),
                ),
            ),
        )
        d = _dump(params)
        self.assertEqual(d["distribution"]["tail_extrapolation"]["lower"], {"power": 0.3, "min": 0.0})

    def test_loss_calculation_params(self):
        params = _params(
            loss_calculation=ConSimLossCalculation(
                material_categories=[
                    ConSimMaterialCategory(cutoff_grade=0.0, metal_price=0, label="waste"),
                    ConSimMaterialCategory(cutoff_grade=0.5, metal_price=200, label="ore"),
                ],
                processing_cost=20.0,
                mining_waste_cost=5.0,
                mining_ore_cost=10.0,
                metal_recovery_fraction=0.85,
                target_attribute=CreateAttribute(name="loss_cat"),
            ),
        )
        d = _dump(params)
        lc = d["loss_calculation"]
        self.assertEqual(len(lc["material_categories"]), 2)
        self.assertEqual(lc["processing_cost"], 20.0)

    def test_location_wise_quantiles(self):
        params = _params(location_wise_quantiles=[0.1, 0.5, 0.9])
        d = _dump(params)
        self.assertEqual(d["location_wise_quantiles"], [0.1, 0.5, 0.9])

    def test_report_context(self):
        params = _params(
            perform_validation=True,
            report_context=ReportContext(
                title="Simulation QC",
                details=[ValidationReportContextItem(label="Deposit", value="TestDeposit")],
            ),
        )
        d = _dump(params)
        self.assertTrue(d["perform_validation"])
        self.assertEqual(d["report_context"]["title"], "Simulation QC")

    def test_report_mean_thresholds(self):
        params = _params(
            perform_validation=True,
            report_mean_thresholds=ReportMeanThresholds(acceptable=0.02, marginal=0.05),
        )
        d = _dump(params)
        self.assertEqual(d["report_mean_thresholds"]["acceptable"], 0.02)

        with self.assertRaisesRegex(ValidationError, "perform_validation=True"):
            _params(report_mean_thresholds=ReportMeanThresholds(acceptable=0.02, marginal=0.05))

    def test_filter_single_condition(self):
        params = _params(
            filter=Filter(
                where=FilterCondition(attribute="attributes[?name=='domain']", operator="in", values=["LMS1", "LMS2"]),
            ),
        )
        d = _dump(params)
        where = d["filter"]["where"]
        self.assertEqual(where["type"], "condition")
        self.assertEqual(where["operator"], "in")
        self.assertEqual(where["values"], ["LMS1", "LMS2"])
        self.assertEqual(where["attribute"], "attributes[?name=='domain']")

    def test_source_filter_numeric(self):
        params = _params(
            source_filter=Filter(
                where=FilterCondition(
                    attribute="locations.attributes[?name=='grade']",
                    operator="greater_than_or_equal_to",
                    threshold=0.5,
                ),
            ),
        )
        d = _dump(params)
        where = d["source_filter"]["where"]
        self.assertEqual(where["operator"], "greater_than_or_equal_to")
        self.assertEqual(where["threshold"], 0.5)

    def test_filter_composite_all_of(self):
        params = _params(
            filter=Filter(
                where=AllOfFilter(
                    filters=[
                        FilterCondition(attribute="attributes[?name=='domain']", operator="in", values=[1, 2]),
                        FilterCondition(attribute="attributes[?name=='grade']", operator="greater_than", threshold=0.1),
                    ],
                ),
            ),
        )
        d = _dump(params)
        where = d["filter"]["where"]
        self.assertEqual(where["type"], "all_of")
        self.assertEqual(len(where["filters"]), 2)
        self.assertEqual(where["filters"][0]["values"], [1, 2])

    def test_filter_condition_requires_matching_payload(self):
        with self.assertRaises(ValueError):
            FilterCondition(attribute="attributes[?name=='domain']", operator="in", threshold=1.0)
        with self.assertRaises(ValueError):
            FilterCondition(attribute="attributes[?name=='grade']", operator="greater_than", values=[1])

    def test_probability_and_mean_above_cutoff(self):
        params = _params(probability_above_cutoff=[0.5, 1.0], mean_above_cutoff=[0.5])
        d = _dump(params)
        self.assertEqual(d["probability_above_cutoff"], [0.5, 1.0])
        self.assertEqual(d["mean_above_cutoff"], [0.5])


# ---------------------------------------------------------------------------
class TestConSimResult(unittest.TestCase):
    def _make_result(self) -> ConSimResult:
        return ConSimResult(MagicMock(), _make_result_model())

    def test_target_name(self):
        self.assertEqual(self._make_result().target_name, "SimGrid")

    def test_target_reference(self):
        self.assertEqual(self._make_result().target_reference, GRID_URL)

    def test_summary_attributes(self):
        r = self._make_result()
        self.assertEqual(r.summary_attributes.mean.name, "sim_mean")
        self.assertEqual(r.summary_attributes.variance.name, "sim_var")

    def test_quantile_attributes_empty(self):
        r = self._make_result()
        self.assertEqual(r.quantile_attributes, [])

    def test_cutoff_attributes(self):
        model = _make_result_model()
        model.target.probability_above_cutoff_attributes = [
            ConSimCutoffAttribute(reference="ref_p", name="prob_above_0_5", cutoff=0.5),
        ]
        model.target.mean_above_cutoff_attributes = [
            ConSimCutoffAttribute(reference="ref_m", name="mean_above_0_5", cutoff=0.5),
        ]
        r = ConSimResult(MagicMock(), model)
        self.assertEqual(r.probability_above_cutoff_attributes[0].cutoff, 0.5)
        self.assertEqual(r.mean_above_cutoff_attributes[0].name, "mean_above_0_5")

    def test_cutoff_attributes_empty(self):
        r = self._make_result()
        self.assertEqual(r.probability_above_cutoff_attributes, [])
        self.assertEqual(r.mean_above_cutoff_attributes, [])

    def test_validation_summary_none(self):
        r = self._make_result()
        self.assertIsNone(r.validation_summary)

    def test_dashboard_url_none(self):
        r = self._make_result()
        self.assertIsNone(r.dashboard_url)

    def test_str(self):
        s = str(self._make_result())
        self.assertIn("Conditional Simulation", s)
        self.assertIn("sim_mean", s)

    def test_with_validation(self):
        model = _make_result_model()
        model.validation_summary = ConSimValidationSummary(reference_mean=5.5, mean=5.3)
        r = ConSimResult(MagicMock(), model)
        s = str(r)
        self.assertIn("5.5", s)


# ---------------------------------------------------------------------------
class TestConSimRunnerAsync(unittest.IsolatedAsyncioTestCase):
    def _make_context(self):
        ctx = MagicMock()
        ctx.get_connector.return_value = MagicMock()
        ctx.get_org_id.return_value = "test-org"
        return ctx

    async def test_runner_submits_correctly(self):
        ctx = self._make_context()
        params = _params()
        job = AsyncMock()
        job.wait_for_results.return_value = _make_result_model()

        with patch(
            "evo.compute.tasks.common.runner.JobClient.submit",
            new_callable=AsyncMock,
            return_value=job,
        ) as mock_submit:
            result = await ConSimRunner(ctx, params)

        mock_submit.assert_called_once()
        _, kwargs = mock_submit.call_args
        self.assertEqual(kwargs["topic"], "geostatistics")
        self.assertEqual(kwargs["task"], "consim")
        self.assertIsInstance(result, ConSimResult)


# ---------------------------------------------------------------------------


def _existing_attribute(name: str, key: str, schema_path: str = "locations.attributes") -> MagicMock:
    """A mock Attribute that satisfies ``isinstance(x, Attribute)``."""
    attr = MagicMock(spec=Attribute)
    attr.name = name
    attr.key = key
    attr.exists = True
    attr._context = MagicMock(schema_path=schema_path)
    attr._obj = MagicMock(metadata=MagicMock(url=ObjectReference(POINTSET_URL)))
    return attr


class TestSourceAttributeAcceptsTypedAttributes(unittest.TestCase):
    def test_existing_attribute_resolves_to_key_expression(self):
        params = _params(source_attribute=_existing_attribute("grade", "abc-key"))
        self.assertEqual(params.source_attribute, "locations.attributes[?key=='abc-key']")

    def test_pending_attribute_is_rejected_with_available_attributes(self):
        parent = MagicMock()
        parent.__iter__.return_value = iter([type("Attr", (), {"name": "au_ppm"})()])
        with self.assertRaises(ValidationError) as ctx:
            _params(source_attribute=PendingAttribute(parent, "grde"))
        self.assertIn("grde", str(ctx.exception))
        self.assertIn("au_ppm", str(ctx.exception))

    def test_block_model_attribute_resolves_to_name_expression(self):
        params = _params(source_attribute=BlockModelAttribute(name="grade", attribute_type="Float64"))
        self.assertEqual(params.source_attribute, "attributes[?name=='grade']")

    def test_typed_attribute_survives_serialisation(self):
        params = _params(source_attribute=_existing_attribute("grade", "abc-key"))
        self.assertEqual(_dump(params)["source_attribute"], "locations.attributes[?key=='abc-key']")

    def test_raw_expression_passes_through_unchanged(self):
        expression = "locations.attributes[?name=='grade']"
        params = _params(source_attribute=expression)
        self.assertEqual(params.source_attribute, expression)
        self.assertEqual(_dump(params)["source_attribute"], expression)

    def test_non_string_is_still_rejected(self):
        with self.assertRaises(ValidationError):
            _params(source_attribute=123)


class TestDistributionWeightsAcceptsTypedAttributes(unittest.TestCase):
    def test_typed_attribute_resolves_to_expression(self):
        dist = DistributionParams(weights=BlockModelAttribute(name="decluster_wt", attribute_type="Float64"))
        self.assertEqual(dist.weights, "attributes[?name=='decluster_wt']")

    def test_raw_expression_passes_through_unchanged(self):
        expression = "locations.attributes[?name=='wt']"
        self.assertEqual(DistributionParams(weights=expression).weights, expression)

    def test_weights_defaults_to_none(self):
        self.assertIsNone(DistributionParams().weights)

    def test_none_weights_still_serialised(self):
        # The service requires the key even when null.
        self.assertIsNone(DistributionParams().model_dump()["weights"])
