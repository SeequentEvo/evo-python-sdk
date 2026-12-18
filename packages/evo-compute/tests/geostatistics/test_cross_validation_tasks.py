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

"""Tests for the cross-validation compute task client."""

from __future__ import annotations

import itertools
import math
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch, sentinel

from evo.objects import ObjectReference
from evo.objects.typed import BlockModel
from evo.objects.typed.attributes import Attribute, BlockModelAttribute, PendingAttribute
from parameterized import parameterized
from pydantic import TypeAdapter, ValidationError

from evo.compute.tasks import (
    BlockDiscretization,
    CreateAttribute,
    Ellipsoid,
    EllipsoidRanges,
    Filter,
    FilterCondition,
    KrigingDiagnostics,
    Rotation,
    SearchNeighborhood,
    Source,
    Target,
    TaskResultList,
    UpdateAttribute,
    run,
)
from evo.compute.tasks.common.results import TaskAttribute
from evo.compute.tasks.geostatistics.cross_validation import (
    CrossValidationEstimator,
    CrossValidationOutputs,
    CrossValidationParameters,
    CrossValidationResult,
    CrossValidationResultModel,
    IDWEstimator,
    KNNEstimator,
    KrigingEstimator,
    LeaveOneDrillholeOut,
    LeaveOneSampleOut,
)
from evo.compute.tasks.geostatistics.idw import IDWParameters
from evo.compute.tasks.geostatistics.knn import KNNParameters
from evo.compute.tasks.geostatistics.kriging import RECOMMENDED_DIAGNOSTIC_NAMES, KrigingMethod, KrigingParameters

_MODULE = "evo.compute.tasks.geostatistics.cross_validation"
_ESTIMATORS = TypeAdapter(CrossValidationEstimator)


def _object_url(object_id: str) -> str:
    return (
        "https://hub.test.evo.bentley.com/geoscience-object/orgs/00000000-0000-0000-0000-000000000001"
        f"/workspaces/00000000-0000-0000-0000-000000000002/objects/{object_id}"
    )


POINTSET_URL = _object_url("00000000-0000-0000-0000-000000000010")
VARIOGRAM_URL = _object_url("00000000-0000-0000-0000-000000000030")
OTHER_OBJECT_URL = _object_url("00000000-0000-0000-0000-000000000040")
GRID_URL = _object_url("00000000-0000-0000-0000-000000000050")

KV = RECOMMENDED_DIAGNOSTIC_NAMES["kriging_variance"]
NS = RECOMMENDED_DIAGNOSTIC_NAMES["num_samples"]

# =============================================================================
# Parameters and the payloads they should send
# =============================================================================

SOURCE = Source(object=POINTSET_URL, attribute="locations.attributes[?key=='cu']")
SOURCE_PAYLOAD = {"object": POINTSET_URL, "attribute": "locations.attributes[?key=='cu']"}

SOURCE_FILTER = Filter(
    where=FilterCondition(attribute="locations.attributes[?name=='domain']", operator="in", values=["West"])
)
SOURCE_FILTER_PAYLOAD = {
    "where": {
        "type": "condition",
        "attribute": "locations.attributes[?name=='domain']",
        "operator": "in",
        "values": ["West"],
    }
}

# Sets every sector and drillhole limit, so the payload tests show that each estimator sends all of them.
NEIGHBORHOOD = SearchNeighborhood(
    ellipsoid=Ellipsoid(
        ranges=EllipsoidRanges(major=200.0, semi_major=150.0, minor=100.0),
        rotation=Rotation(dip_azimuth=15.0, dip=70.0, pitch=0.0),
    ),
    max_samples=20,
    min_samples=4,
    max_empty_octants=3,
    max_samples_per_octant=3,
    max_empty_quadrants=1,
    max_samples_per_quadrant=5,
    max_samples_per_drillhole=4,
    max_drillholes=6,
    min_drillholes=2,
    drillhole_limit_scope="octant",
)
NEIGHBORHOOD_PAYLOAD = {
    "ellipsoid": {
        "ellipsoid_ranges": {"major": 200.0, "semi_major": 150.0, "minor": 100.0},
        "rotation": {"dip_azimuth": 15.0, "dip": 70.0, "pitch": 0.0},
    },
    "max_samples": 20,
    "min_samples": 4,
    "max_empty_octants": 3,
    "max_samples_per_octant": 3,
    "max_empty_quadrants": 1,
    "max_samples_per_quadrant": 5,
    "max_samples_per_drillhole": 4,
    "max_drillholes": 6,
    "min_drillholes": 2,
    "drillhole_limit_scope": "octant",
}

KRIGING_PAYLOAD = {
    "type": "kriging",
    "variogram": VARIOGRAM_URL,
    "neighborhood": NEIGHBORHOOD_PAYLOAD,
    "kriging_method": {"type": "ordinary"},
}
KNN_PAYLOAD = {"type": "knn", "neighborhood": NEIGHBORHOOD_PAYLOAD}
IDW_PAYLOAD = {"type": "idw", "neighborhood": NEIGHBORHOOD_PAYLOAD, "power": 2.0}

VALIDATION_CASES = [
    ("sample", LeaveOneSampleOut(), {"type": "sample"}),
    ("drillhole", LeaveOneDrillholeOut(), {"type": "drillhole"}),
]
ESTIMATOR_CASES = [
    ("ordinary_kriging", KrigingEstimator(variogram=VARIOGRAM_URL, neighborhood=NEIGHBORHOOD), KRIGING_PAYLOAD),
    (
        "simple_kriging_with_diagnostics",
        KrigingEstimator(
            variogram=VARIOGRAM_URL,
            neighborhood=NEIGHBORHOOD,
            kriging_method=KrigingMethod.simple(mean=1.5),
            diagnostics=KrigingDiagnostics(kriging_variance=True),
        ),
        {
            **KRIGING_PAYLOAD,
            "kriging_method": {"type": "simple", "mean": 1.5},
            "diagnostics": {"kriging_variance": {"operation": "create", "name": KV}},
        },
    ),
    ("knn", KNNEstimator(neighborhood=NEIGHBORHOOD), KNN_PAYLOAD),
    ("idw", IDWEstimator(neighborhood=NEIGHBORHOOD, power=2.0), IDW_PAYLOAD),
]
PAYLOAD_CASES = [
    (f"{v_label}_{e_label}", validation, v_payload, estimator, e_payload)
    for (v_label, validation, v_payload), (e_label, estimator, e_payload) in itertools.product(
        VALIDATION_CASES, ESTIMATOR_CASES
    )
]

# =============================================================================
# Result payloads
# =============================================================================

# Example values. The SDK passes them through unchanged, so none of them is calculated in these tests.
STATISTICS_PAYLOAD = {
    "evaluated_count": 50,
    "valid_count": 48,
    "invalid_count": 2,
    "mean_true": 1.25,
    "mean_estimate": 1.22,
    "variance_true": 0.64,
    "variance_estimate": 0.49,
    "mean_error": -0.03,
    "mean_absolute_error": 0.18,
    "mean_squared_error": 0.0625,
    "root_mean_squared_error": 0.25,
    "error_variance": 0.0616,
    "correlation": 0.88,
    "regression_slope": 0.96,
    "regression_intercept": 0.0788,
}
KRIGING_STATISTICS_PAYLOAD = {
    "standardized_count": 48,
    "mean_kriging_variance": 0.065,
    "mean_standardized_error": -0.04,
    "standardized_error_variance": 0.97,
}

KRIGING_RESULT_PAYLOAD = {
    "message": "Cross-validation completed: 48 of 50 samples produced an estimate.",
    "source": {
        "reference": POINTSET_URL,
        "name": "Composites",
        "description": None,
        "schema_id": "/objects/pointset/1.2.0/pointset.schema.json",
        "estimate": {"reference": "locations.attributes[?key=='est']", "name": "cv_estimate"},
        "error": {"reference": "locations.attributes[?key=='err']", "name": "cv_error"},
        "diagnostics": {
            "kriging_variance": {"reference": "locations.attributes[?key=='kv']", "name": KV},
            "num_samples": {"reference": "locations.attributes[?key=='ns']", "name": NS},
        },
    },
    "statistics": STATISTICS_PAYLOAD,
    "kriging_statistics": KRIGING_STATISTICS_PAYLOAD,
}
KNN_RESULT_PAYLOAD = {
    **KRIGING_RESULT_PAYLOAD,
    "source": {**KRIGING_RESULT_PAYLOAD["source"], "error": None, "diagnostics": None},
    "kriging_statistics": None,
}
# A run where no sample got an estimate, so every statistic except the counts is undefined.
NO_ESTIMATE_RESULT_PAYLOAD = {
    **KRIGING_RESULT_PAYLOAD,
    "message": "Cross-validation completed: 0 of 50 samples produced an estimate.",
    "statistics": {**dict.fromkeys(STATISTICS_PAYLOAD), "evaluated_count": 50, "valid_count": 0, "invalid_count": 50},
    "kriging_statistics": {**dict.fromkeys(KRIGING_STATISTICS_PAYLOAD), "standardized_count": 0},
}

# =============================================================================
# Helpers
# =============================================================================


def _dump(params: CrossValidationParameters) -> dict[str, Any]:
    """Serialize the parameters the same way the task runner does."""
    return params.model_dump(mode="json", by_alias=True, exclude_none=True)


def _mock_object(url: str) -> MagicMock:
    obj = MagicMock()
    obj.metadata.url = ObjectReference(url)
    return obj


def _existing_attribute(
    name: str, key: str, *, object_url: str = POINTSET_URL, attribute_type: str = "scalar"
) -> MagicMock:
    """An existing pointset attribute, like ``pointset.attributes["grade"]``."""
    attribute = MagicMock(spec=Attribute)
    attribute.name = name
    attribute.key = key
    attribute.exists = True
    attribute.attribute_type = attribute_type
    attribute._context = MagicMock(schema_path="locations.attributes")
    attribute._obj = _mock_object(object_url)
    return attribute


def _new_attribute(name: str) -> PendingAttribute:
    """A pointset attribute that does not exist yet."""
    parent = MagicMock()
    parent._obj = _mock_object(POINTSET_URL)
    return PendingAttribute(parent, name)


OTHER_OBJECT_ATTRIBUTE = _existing_attribute("other", "other-key", object_url=OTHER_OBJECT_URL)
INTEGER_ATTRIBUTE = _existing_attribute("count", "count-key", attribute_type="integer")
SHARED_REFERENCE = "locations.attributes[?key=='shared']"


def _kriging_params(
    outputs: Any, diagnostics: KrigingDiagnostics | None = None, *, source: Source = SOURCE
) -> CrossValidationParameters:
    return CrossValidationParameters(
        source=source,
        validation=LeaveOneSampleOut(),
        estimator=KrigingEstimator(variogram=VARIOGRAM_URL, neighborhood=NEIGHBORHOOD, diagnostics=diagnostics),
        outputs=outputs,
    )


def _result(payload: dict[str, Any], context: MagicMock | None = None) -> CrossValidationResult:
    return CrossValidationResult(context or MagicMock(), CrossValidationResultModel.model_validate(payload))


# =============================================================================
# Tests
# =============================================================================


class TestCrossValidationParameters(unittest.TestCase):
    @parameterized.expand(PAYLOAD_CASES)
    def test_payload_matches_the_task_contract(
        self,
        _label: str,
        validation: LeaveOneSampleOut | LeaveOneDrillholeOut,
        validation_payload: dict[str, Any],
        estimator: KrigingEstimator | KNNEstimator | IDWEstimator,
        estimator_payload: dict[str, Any],
    ) -> None:
        params = CrossValidationParameters(
            source=SOURCE,
            validation=validation,
            estimator=estimator,
            outputs=CrossValidationOutputs(estimate="cv_estimate", error="cv_error"),
        )
        expected = {
            "source": SOURCE_PAYLOAD,
            "validation": validation_payload,
            "estimator": estimator_payload,
            "outputs": {
                "estimate": {"operation": "create", "name": "cv_estimate"},
                "error": {"operation": "create", "name": "cv_error"},
            },
        }

        self.assertEqual(_dump(params), expected)
        self.assertEqual(_dump(CrossValidationParameters.model_validate(expected)), expected)

    @parameterized.expand([("sample", LeaveOneSampleOut()), ("drillhole", LeaveOneDrillholeOut())])
    def test_validation_can_be_given_by_name(
        self, name: str, expected: LeaveOneSampleOut | LeaveOneDrillholeOut
    ) -> None:
        params = CrossValidationParameters(
            source=SOURCE, validation=name, estimator=KNNEstimator(neighborhood=NEIGHBORHOOD), outputs="cv_estimate"
        )

        self.assertEqual(params.validation, expected)

    @parameterized.expand(
        [
            ("unknown_name", "k_fold"),
            ("missing_type", {}),
            ("unsupported_strategy", {"type": "k_fold", "folds": 5}),
            ("sample_with_options", {"type": "sample", "samples": [0, 5]}),
            ("drillhole_with_options", {"type": "drillhole", "drillhole_id": "DH001"}),
        ]
    )
    def test_unsupported_validation_is_rejected(self, _label: str, validation: str | dict[str, Any]) -> None:
        with self.assertRaises(ValidationError):
            CrossValidationParameters(
                source=SOURCE,
                validation=validation,
                estimator=KNNEstimator(neighborhood=NEIGHBORHOOD),
                outputs="cv_estimate",
            )

    @parameterized.expand(
        [
            ("missing_type", {"neighborhood": NEIGHBORHOOD_PAYLOAD}),
            ("unsupported_estimator", {**KNN_PAYLOAD, "type": "rbf"}),
            ("knn_with_power", {**KNN_PAYLOAD, "power": 2.0}),
            ("kriging_without_variogram", {"type": "kriging", "neighborhood": NEIGHBORHOOD_PAYLOAD}),
            ("ordinary_kriging_with_mean", {**KRIGING_PAYLOAD, "kriging_method": {"type": "ordinary", "mean": 1.0}}),
            ("simple_kriging_without_mean", {**KRIGING_PAYLOAD, "kriging_method": {"type": "simple"}}),
            ("idw_without_power", {"type": "idw", "neighborhood": NEIGHBORHOOD_PAYLOAD}),
            ("idw_zero_power", {**IDW_PAYLOAD, "power": 0.0}),
            ("idw_negative_power", {**IDW_PAYLOAD, "power": -2.0}),
            ("idw_nan_power", {**IDW_PAYLOAD, "power": math.nan}),
            ("idw_infinite_power", {**IDW_PAYLOAD, "power": math.inf}),
            ("idw_boolean_power", {**IDW_PAYLOAD, "power": True}),
        ]
    )
    def test_invalid_estimator_is_rejected(self, _label: str, estimator: dict[str, Any]) -> None:
        with self.assertRaises(ValidationError):
            _ESTIMATORS.validate_python(estimator)

    def test_typed_source_attribute_is_converted_to_a_source(self) -> None:
        params = CrossValidationParameters(
            source=_existing_attribute("cu", "cu-key"),
            validation="sample",
            estimator=KNNEstimator(neighborhood=NEIGHBORHOOD),
            outputs="cv_estimate",
        )

        self.assertEqual(params.source, Source(object=POINTSET_URL, attribute="locations.attributes[?key=='cu-key']"))

    def test_source_filter_is_sent_inside_the_source(self) -> None:
        params = CrossValidationParameters(
            source=SOURCE,
            source_filter=SOURCE_FILTER,
            validation="sample",
            estimator=KNNEstimator(neighborhood=NEIGHBORHOOD),
            outputs="cv_estimate",
        )

        self.assertEqual(
            _dump(params),
            {
                "source": {**SOURCE_PAYLOAD, "filter": SOURCE_FILTER_PAYLOAD},
                "validation": {"type": "sample"},
                "estimator": KNN_PAYLOAD,
                "outputs": {"estimate": {"operation": "create", "name": "cv_estimate"}},
            },
        )


class TestCrossValidationFromEstimation(unittest.TestCase):
    @parameterized.expand(
        [
            (
                "kriging",
                KrigingParameters(
                    source=SOURCE,
                    source_filter=SOURCE_FILTER,
                    target=Target.new_attribute(GRID_URL, "grade_ok"),
                    variogram=VARIOGRAM_URL,
                    neighborhood=NEIGHBORHOOD,
                    kriging_method=KrigingMethod.simple(mean=1.5),
                    block_discretization=BlockDiscretization(nx=2, ny=2, nz=2),
                    diagnostics=KrigingDiagnostics(kriging_variance=True),
                ),
                {**KRIGING_PAYLOAD, "kriging_method": {"type": "simple", "mean": 1.5}},
            ),
            (
                "idw",
                IDWParameters(
                    source=SOURCE,
                    source_filter=SOURCE_FILTER,
                    target=Target.new_attribute(GRID_URL, "grade_idw"),
                    neighborhood=NEIGHBORHOOD,
                    power=2.0,
                ),
                IDW_PAYLOAD,
            ),
            (
                "knn",
                KNNParameters(
                    source=SOURCE,
                    source_filter=SOURCE_FILTER,
                    target=Target.new_attribute(GRID_URL, "grade_knn"),
                    neighborhood=NEIGHBORHOOD,
                ),
                KNN_PAYLOAD,
            ),
        ]
    )
    def test_estimation_settings_are_reused_and_target_settings_are_not(
        self,
        _label: str,
        estimation: KrigingParameters | IDWParameters | KNNParameters,
        estimator_payload: dict[str, Any],
    ) -> None:
        params = CrossValidationParameters.from_estimation(estimation, validation="drillhole", outputs="cv_estimate")

        self.assertEqual(
            _dump(params),
            {
                "source": {**SOURCE_PAYLOAD, "filter": SOURCE_FILTER_PAYLOAD},
                "validation": {"type": "drillhole"},
                "estimator": estimator_payload,
                "outputs": {"estimate": {"operation": "create", "name": "cv_estimate"}},
            },
        )

    def test_other_task_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "Cannot cross-validate Source"):
            CrossValidationParameters.from_estimation(SOURCE, validation="sample", outputs="cv_estimate")


class TestCrossValidationOutputs(unittest.TestCase):
    @parameterized.expand(
        [
            ("name", "cv_estimate", CreateAttribute(name="cv_estimate")),
            ("new_attribute", _new_attribute("cv_estimate"), CreateAttribute(name="cv_estimate")),
            (
                "existing_attribute",
                _existing_attribute("cv_estimate", "est-key"),
                UpdateAttribute(reference="locations.attributes[?key=='est-key']"),
            ),
            (
                "existing_block_model_attribute",
                BlockModelAttribute(name="cv_estimate", attribute_type="Float64", obj=_mock_object(POINTSET_URL)),
                UpdateAttribute(reference="attributes[?name=='cv_estimate']"),
            ),
        ]
    )
    def test_output_accepts_a_name_or_an_attribute(
        self, _label: str, value: Any, expected: CreateAttribute | UpdateAttribute
    ) -> None:
        self.assertEqual(CrossValidationOutputs(estimate=value).estimate, expected)

    @parameterized.expand(
        [
            ("name", "cv_estimate"),
            ("existing_attribute", _existing_attribute("cv_estimate", "est-key")),
            ("specification", UpdateAttribute(reference="locations.attributes[?key=='est-key']")),
        ]
    )
    def test_outputs_can_be_just_the_estimate(self, _label: str, estimate: Any) -> None:
        self.assertEqual(_kriging_params(estimate).outputs, CrossValidationOutputs(estimate=estimate))

    @parameterized.expand(
        [
            ("estimate", {"estimate": INTEGER_ATTRIBUTE}),
            ("error", {"estimate": "cv_estimate", "error": INTEGER_ATTRIBUTE}),
        ]
    )
    def test_output_cannot_update_a_non_floating_point_attribute(self, output: str, outputs: dict[str, Any]) -> None:
        with self.assertRaisesRegex(ValidationError, f"Output '{output}' writes floating-point values"):
            CrossValidationOutputs(**outputs)

    @parameterized.expand(
        [
            ("same_name", {"estimate": "cv", "error": "cv"}),
            (
                "same_reference",
                {
                    "estimate": UpdateAttribute(reference=SHARED_REFERENCE),
                    "error": UpdateAttribute(reference=SHARED_REFERENCE),
                },
            ),
        ]
    )
    def test_estimate_and_error_must_not_share_an_attribute(self, _label: str, outputs: dict[str, Any]) -> None:
        with self.assertRaisesRegex(ValidationError, "output 'estimate' and output 'error' both write"):
            CrossValidationOutputs(**outputs)

    @parameterized.expand(
        [
            (
                "estimate_name",
                {"estimate": KV},
                KrigingDiagnostics(kriging_variance=True),
                "output 'estimate' and diagnostic 'kriging_variance'",
            ),
            (
                "error_name",
                {"estimate": "cv_estimate", "error": NS},
                KrigingDiagnostics(num_samples=True),
                "output 'error' and diagnostic 'num_samples'",
            ),
            (
                "existing_estimate_name",
                {"estimate": _existing_attribute(KV, "kv-key")},
                KrigingDiagnostics(kriging_variance=True),
                "output 'estimate' and diagnostic 'kriging_variance'",
            ),
            (
                "estimate_reference",
                {"estimate": UpdateAttribute(reference=SHARED_REFERENCE)},
                KrigingDiagnostics(kriging_variance=UpdateAttribute(reference=SHARED_REFERENCE)),
                "output 'estimate' and diagnostic 'kriging_variance'",
            ),
        ]
    )
    def test_outputs_and_diagnostics_must_not_share_an_attribute(
        self, _label: str, outputs: dict[str, Any], diagnostics: KrigingDiagnostics, conflict: str
    ) -> None:
        with self.assertRaisesRegex(ValidationError, f"{conflict} both write"):
            _kriging_params(outputs, diagnostics)

    @parameterized.expand(
        [
            ("estimate", {"estimate": OTHER_OBJECT_ATTRIBUTE}, None, "Output 'estimate'"),
            ("error", {"estimate": "cv_estimate", "error": OTHER_OBJECT_ATTRIBUTE}, None, "Output 'error'"),
            (
                "diagnostic",
                {"estimate": "cv_estimate"},
                KrigingDiagnostics(kriging_variance=OTHER_OBJECT_ATTRIBUTE),
                "Diagnostic 'kriging_variance'",
            ),
        ]
    )
    def test_outputs_must_be_on_the_source_object(
        self, _label: str, outputs: dict[str, Any], diagnostics: KrigingDiagnostics | None, output: str
    ) -> None:
        with self.assertRaisesRegex(ValidationError, f"{output} references an attribute of a different object"):
            _kriging_params(outputs, diagnostics)

    def test_source_object_check_ignores_the_object_version(self) -> None:
        params = _kriging_params(
            {"estimate": _existing_attribute("cv_estimate", "est-key")},
            source=Source(object=f"{POINTSET_URL}?version=123", attribute="locations.attributes[?key=='cu']"),
        )

        self.assertEqual(params.outputs.estimate, UpdateAttribute(reference="locations.attributes[?key=='est-key']"))


class TestCrossValidationResult(unittest.IsolatedAsyncioTestCase):
    def test_kriging_result_exposes_written_attributes_and_statistics(self) -> None:
        result = _result(KRIGING_RESULT_PAYLOAD)
        written_diagnostics = KRIGING_RESULT_PAYLOAD["source"]["diagnostics"]

        self.assertEqual(
            result.diagnostics,
            {name: TaskAttribute(**attribute) for name, attribute in written_diagnostics.items()},
        )
        self.assertEqual(result.statistics.model_dump(), STATISTICS_PAYLOAD)
        self.assertEqual(result.kriging_statistics.model_dump(), KRIGING_STATISTICS_PAYLOAD)
        self.assertEqual(result.schema.sub_classification, "pointset")
        self.assertEqual(
            str(result),
            "\n".join(
                [
                    "✓ Cross-Validation Result",
                    "  Message:   Cross-validation completed: 48 of 50 samples produced an estimate.",
                    "  Source:    Composites",
                    "  Estimate:  cv_estimate",
                    "  Error:     cv_error",
                    "  Diagnostics: KV, NS",
                    "  Samples:   48/50 valid (2 invalid)",
                    "  RMSE:      0.2500",
                ]
            ),
        )

    def test_knn_result_has_no_error_diagnostics_or_kriging_statistics(self) -> None:
        result = _result(KNN_RESULT_PAYLOAD)

        self.assertIsNone(result.error_attribute)
        self.assertEqual(result.diagnostics, {})
        self.assertIsNone(result.kriging_statistics)
        self.assertEqual(
            str(result),
            "\n".join(
                [
                    "✓ Cross-Validation Result",
                    "  Message:   Cross-validation completed: 48 of 50 samples produced an estimate.",
                    "  Source:    Composites",
                    "  Estimate:  cv_estimate",
                    "  Samples:   48/50 valid (2 invalid)",
                    "  RMSE:      0.2500",
                ]
            ),
        )

    def test_undefined_statistics_are_none_and_rmse_is_not_shown(self) -> None:
        result = _result(NO_ESTIMATE_RESULT_PAYLOAD)

        self.assertEqual(result.statistics.model_dump(), NO_ESTIMATE_RESULT_PAYLOAD["statistics"])
        self.assertEqual(result.kriging_statistics.model_dump(), NO_ESTIMATE_RESULT_PAYLOAD["kriging_statistics"])
        self.assertNotIn("RMSE", str(result))

    def test_unknown_result_fields_are_ignored(self) -> None:
        payload = {
            **KRIGING_RESULT_PAYLOAD,
            "new_field": 1,
            "source": {**KRIGING_RESULT_PAYLOAD["source"], "new_field": 1},
            "statistics": {**STATISTICS_PAYLOAD, "new_statistic": 1.0},
            "kriging_statistics": {**KRIGING_STATISTICS_PAYLOAD, "new_statistic": 1.0},
        }

        self.assertEqual(
            CrossValidationResultModel.model_validate(payload),
            CrossValidationResultModel.model_validate(KRIGING_RESULT_PAYLOAD),
        )

    def test_task_result_list_shows_source_and_estimate_names(self) -> None:
        self.assertEqual(
            str(TaskResultList([_result(KRIGING_RESULT_PAYLOAD)])),
            "✓ 1 Cross-Validation Result(s)\n  1. Composites → cv_estimate",
        )

    @parameterized.expand(
        [
            ("spatial_object", MagicMock(), call("grade", "cv_estimate")),
            ("block_model", MagicMock(spec=BlockModel), call(columns=["grade", "cv_estimate"])),
        ]
    )
    async def test_to_dataframe_loads_the_requested_columns(
        self, _label: str, source_object: MagicMock, expected_call: Any
    ) -> None:
        context = MagicMock()
        source_object.to_dataframe = AsyncMock(return_value=sentinel.dataframe)

        with patch(f"{_MODULE}.object_from_reference", new_callable=AsyncMock, return_value=source_object) as load:
            dataframe = await _result(KRIGING_RESULT_PAYLOAD, context).to_dataframe("grade", "cv_estimate")

        load.assert_awaited_once_with(context, POINTSET_URL)
        self.assertEqual(source_object.to_dataframe.await_args, expected_call)
        self.assertIs(dataframe, sentinel.dataframe)

    async def test_to_dataframe_rejects_unsupported_source_objects(self) -> None:
        with patch(f"{_MODULE}.object_from_reference", new_callable=AsyncMock, return_value=object()):
            with self.assertRaisesRegex(TypeError, "Don't know how to get DataFrame"):
                await _result(KRIGING_RESULT_PAYLOAD).to_dataframe()


class TestCrossValidationRunner(unittest.IsolatedAsyncioTestCase):
    async def test_run_submits_the_task_and_returns_a_typed_result(self) -> None:
        context = MagicMock()
        params = CrossValidationParameters(
            source=SOURCE,
            validation="sample",
            estimator=KNNEstimator(neighborhood=NEIGHBORHOOD),
            outputs="cv_estimate",
        )
        job = AsyncMock()
        job.wait_for_results.return_value = CrossValidationResultModel.model_validate(KNN_RESULT_PAYLOAD)

        with patch(
            "evo.compute.tasks.common.runner.JobClient.submit", new_callable=AsyncMock, return_value=job
        ) as submit:
            result = await run(context, params, preview_flags=["geostatistics-preview"])

        connector = context.get_connector.return_value
        connector.with_preview_flags.assert_called_once_with(["geostatistics-preview"], preview=False)
        submit.assert_awaited_once_with(
            connector=connector.with_preview_flags.return_value,
            org_id=context.get_org_id.return_value,
            topic="geostatistics",
            task="cross-validation",
            parameters=_dump(params),
            result_type=CrossValidationResultModel,
        )
        self.assertIsInstance(result, CrossValidationResult)
