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

"""Tests for the compute tasks module imports and basic functionality."""

import contextlib
import inspect
import unittest
import warnings
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from evo.common import StaticContext
from evo.common.test_tools import ORG, TestWithConnector
from evo.objects.exceptions import SchemaIDFormatError
from pydantic import ValidationError

from evo.compute.tasks import SearchNeighborhood, SimpleSearchNeighborhood, run
from evo.compute.tasks.common import Ellipsoid, EllipsoidRanges, Rotation
from evo.compute.tasks.common.results import TaskAttribute, TaskResultList, TaskTarget
from evo.compute.tasks.common.runner import TaskRegistry, TaskRunner, run_tasks
from evo.compute.tasks.common.source_target import _convert_object_reference
from evo.compute.tasks.geostatistics.break_ties import BreakTiesParameters, BreakTiesRunner
from evo.compute.tasks.geostatistics.kriging import (
    KrigingMethod,
    KrigingParameters,
    KrigingResult,
    KrigingResultModel,
    KrigingRunner,
    KrigingTargetResult,
    OrdinaryKriging,
    SimpleKriging,
)


class TestTaskRegistry(unittest.TestCase):
    """Tests for the task registry system."""

    def test_kriging_parameters_registered(self):
        """KrigingParameters should be registered with the task registry."""
        registry = TaskRegistry()
        runner_cls = registry.get_runner(KrigingParameters)
        self.assertIsNotNone(runner_cls)
        self.assertIs(runner_cls, KrigingRunner)

    def test_unregistered_type_returns_none(self):
        """Unregistered types should return None from get_runner."""
        registry = TaskRegistry()

        class UnregisteredParams:
            pass

        runner_cls = registry.get_runner(UnregisteredParams)
        self.assertIsNone(runner_cls)

    def test_registry_get_runner_for_params_raises_on_unknown(self):
        """get_runner_for_params should raise TypeError for unregistered types."""
        registry = TaskRegistry()

        class UnknownParams:
            pass

        with self.assertRaises(TypeError) as ctx:
            registry.get_runner_for_params(UnknownParams())

        self.assertIn("UnknownParams", str(ctx.exception))


class TestTaskRunnerSubclass(unittest.TestCase):
    """Tests for the TaskRunner __init_subclass__ mechanism."""

    def test_kriging_runner_has_correct_topic_and_task(self):
        """KrigingRunner should have topic='geostatistics' and task='kriging'."""
        self.assertEqual(KrigingRunner.topic, "geostatistics")
        self.assertEqual(KrigingRunner.task, "kriging")

    def test_kriging_runner_has_correct_types(self):
        """KrigingRunner should have correct params_type, result_model_type, and result_type."""
        self.assertIs(KrigingRunner.params_type, KrigingParameters)
        self.assertIs(KrigingRunner.result_model_type, KrigingResultModel)
        self.assertIs(KrigingRunner.result_type, KrigingResult)

    def test_runner_scopes_connector_to_the_preview_flags_passed(self):
        """TaskRunner.__init__ should scope the connector to the preview flags the caller passes."""
        mock_context = MagicMock()
        runner = BreakTiesRunner(
            mock_context, MagicMock(spec=BreakTiesParameters), preview_flags=["geostatistics-preview"]
        )
        connector = mock_context.get_connector.return_value
        connector.with_preview_flags.assert_called_once_with(["geostatistics-preview"], preview=False)
        self.assertIs(runner._connector, connector.with_preview_flags.return_value)

    def test_runner_sends_no_preview_flags_by_default(self):
        """TaskRunner.__init__ should not add preview flags the caller didn't pass."""
        mock_context = MagicMock()
        BreakTiesRunner(mock_context, MagicMock(spec=BreakTiesParameters))
        mock_context.get_connector.return_value.with_preview_flags.assert_called_once_with((), preview=False)

    def test_runner_forwards_deprecated_preview_kwarg(self):
        """TaskRunner.__init__ should forward the deprecated 'preview' keyword argument to the connector."""
        mock_context = MagicMock()
        KrigingRunner(mock_context, MagicMock(spec=KrigingParameters), preview=True)
        mock_context.get_connector.return_value.with_preview_flags.assert_called_once_with((), preview=True)


class TestPreviewFlagSignatures(unittest.TestCase):
    """Tests for the preview flag signatures on run()."""

    def test_run_function_accepts_preview_kwarg(self):
        """The public run() function should accept a 'preview' keyword argument defaulting to False."""
        sig = inspect.signature(run)
        self.assertIn("preview", sig.parameters)
        self.assertEqual(sig.parameters["preview"].default, False)

    def test_run_tasks_accepts_preview_kwarg(self):
        """run_tasks() should accept a 'preview' keyword argument defaulting to False."""
        sig = inspect.signature(run_tasks)
        self.assertIn("preview", sig.parameters)
        self.assertEqual(sig.parameters["preview"].default, False)

    def test_run_helpers_accept_preview_flags_kwarg(self):
        """run(), run_tasks() and TaskRunner should accept 'preview_flags' defaulting to no flags."""
        for func in (run, run_tasks, TaskRunner.__init__):
            with self.subTest(func=func.__qualname__):
                parameter = inspect.signature(func).parameters["preview_flags"]
                self.assertIs(inspect.Parameter.KEYWORD_ONLY, parameter.kind)
                self.assertEqual((), parameter.default)


def _mock_kriging_context():
    """Create a mock context + connector for kriging preview tests."""
    mock_connector = MagicMock()

    mock_context = MagicMock()
    mock_context.get_connector.return_value = mock_connector
    mock_context.get_org_id.return_value = "test-org-id"
    return mock_context, mock_connector


def _mock_kriging_job():
    """Create a mock job that returns a valid KrigingResult."""
    mock_job = AsyncMock()
    mock_job.wait_for_results.return_value = KrigingResultModel(
        message="ok",
        target=KrigingTargetResult(
            reference="ref",
            name="t",
            description=None,
            schema_id="s",
            attribute=TaskAttribute(reference="ar", name="an"),
        ),
    )
    return mock_job


class TestPreviewFlagBehavior(TestWithConnector):
    """Tests for the API-Preview header that compute task runners send."""

    def setUp(self) -> None:
        super().setUp()
        self.context = StaticContext(connector=self.connector, org_id=ORG.id)

    @contextlib.contextmanager
    def _mock_job_lifecycle(self):
        job_url = f"{self.connector.base_url}compute/orgs/{ORG.id}/geostatistics/task/{uuid4()}/status"
        with (
            self.transport.set_http_response(303, headers={"Location": job_url}),
            patch("evo.compute.client.JobClient.wait_for_results", AsyncMock()),
            patch.object(KrigingRunner, "_get_result", AsyncMock()),
            patch.object(BreakTiesRunner, "_get_result", AsyncMock()),
        ):
            yield

    def _sent_preview_headers(self) -> list[str | None]:
        return [call.kwargs["headers"].get("API-Preview") for call in self.transport.request.await_args_list]

    async def test_run_sends_only_the_preview_flags_passed_without_warning(self):
        with self._mock_job_lifecycle(), warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            await run(self.context, BreakTiesParameters.model_construct())
            await run(
                self.context,
                BreakTiesParameters.model_construct(),
                preview_flags=["geostatistics-preview", "rfc-185-filters"],
            )

        self.assertEqual([None, "geostatistics-preview, rfc-185-filters"], self._sent_preview_headers())

    async def test_run_sends_the_preview_flags_passed_for_every_task(self):
        with self._mock_job_lifecycle():
            await run(
                self.context,
                [KrigingParameters.model_construct(), BreakTiesParameters.model_construct()],
                preview_flags=["geostatistics-preview"],
            )

        self.assertEqual(["geostatistics-preview"] * 2, self._sent_preview_headers())

    async def test_run_with_preview_sends_only_opt_in_and_warns_at_the_call_site(self):
        with (
            self._mock_job_lifecycle(),
            self.assertWarnsRegex(DeprecationWarning, "preview_flags") as caught,
        ):
            await run(self.context, BreakTiesParameters.model_construct(), preview=True)

        self.assertEqual(__file__, caught.filename)
        self.assertEqual(["opt-in"], self._sent_preview_headers())


class TestTaskResultSchemaType(unittest.TestCase):
    """Tests for schema_type property using ObjectSchema parsing."""

    def _make_result(self, schema_id: str):
        attr = TaskAttribute(reference="ref", name="attr")
        target = KrigingTargetResult(
            reference="ref", name="target", description=None, schema_id=schema_id, attribute=attr
        )
        return KrigingResult(
            context=...,
            model=KrigingResultModel(message="ok", target=target),
        )

    def test_schema_type_parses_valid_schema_id(self):
        """schema_type should return the sub_classification for a valid schema ID."""
        result = self._make_result("/objects/regular-masked-3d-grid/1.0.0/regular-masked-3d-grid.schema.json")
        self.assertEqual(result.schema.sub_classification, "regular-masked-3d-grid")

    def test_schema_type_parses_different_schema(self):
        """schema_type should handle different object schema types."""
        result = self._make_result("/objects/block-model/2.1.0/block-model.schema.json")
        self.assertEqual(result.schema.sub_classification, "block-model")

    def test_schema_type_fails_for_malformed_id(self):
        """schema_type should return the raw schema_id when it cannot be parsed."""
        result = self._make_result("some-unparseable-string")
        with self.assertRaises(SchemaIDFormatError):
            result.schema.sub_classification

    def test_schema_type_fails_for_partial_id(self):
        """schema_type should fall back gracefully for partial schema paths."""
        result = self._make_result("schema/1.0.0")
        with self.assertRaises(SchemaIDFormatError):
            result.schema.sub_classification


class TestKrigingMethod(unittest.TestCase):
    """Tests for kriging method classes."""

    def test_ordinary_kriging_singleton(self):
        """KrigingMethod.ORDINARY should be an OrdinaryKriging instance."""
        self.assertIsInstance(KrigingMethod.ORDINARY, OrdinaryKriging)

    def test_simple_kriging_factory(self):
        """KrigingMethod.simple() should create a SimpleKriging instance."""
        method = KrigingMethod.simple(mean=100.0)
        self.assertIsInstance(method, SimpleKriging)
        self.assertEqual(method.mean, 100.0)

    def test_ordinary_kriging_model_dump(self):
        """OrdinaryKriging should serialize to dict with type='ordinary'."""
        d = OrdinaryKriging().model_dump()
        self.assertEqual(d, {"type": "ordinary"})

    def test_simple_kriging_model_dump(self):
        """SimpleKriging should serialize to dict with type='simple' and mean."""
        d = SimpleKriging(mean=50.0).model_dump()
        self.assertEqual(d, {"type": "simple", "mean": 50.0})


class TestTaskTargetModelValidate(unittest.TestCase):
    """Tests for TaskTarget.model_validate (replaces parse_task_target)."""

    def test_model_validate_from_dict(self):
        """TaskTarget.model_validate should parse a raw API response dict."""
        data = {
            "reference": "ref",
            "name": "target_name",
            "description": "desc",
            "schema_id": "/objects/block-model/2.1.0/block-model.schema.json",
            "attribute": {"reference": "attr_ref", "name": "attr_name"},
        }
        target = TaskTarget.model_validate(data)
        self.assertIsInstance(target, TaskTarget)
        self.assertEqual(target.reference, "ref")
        self.assertEqual(target.name, "target_name")
        self.assertEqual(target.attribute.reference, "attr_ref")
        self.assertEqual(target.attribute.name, "attr_name")


class TestTaskResultPydanticModel(unittest.TestCase):
    """Tests that TaskResult works as a Pydantic BaseModel."""

    def test_kriging_result_model_validate(self):
        """KrigingResult should be constructable via model_validate."""
        data = {
            "message": "ok",
            "target": {
                "reference": "ref",
                "name": "target",
                "schema_id": "s",
                "attribute": {"reference": "ar", "name": "an"},
            },
        }
        result = KrigingResultModel.model_validate(data)
        self.assertIsInstance(result, KrigingResultModel)


class TestConvertObjectReference(unittest.TestCase):
    """Tests for _convert_object_reference BeforeValidator."""

    def test_valid_string_accepted(self):
        """A valid ObjectReference URL string should be converted to a validated str."""
        url = "https://hub.test.evo.bentley.com/geoscience-object/orgs/00000000-0000-0000-0000-000000000001/workspaces/00000000-0000-0000-0000-000000000002/objects/00000000-0000-0000-0000-000000000003"
        result = _convert_object_reference(url)
        self.assertIsInstance(result, str)
        self.assertEqual(result, url)

    def test_raises_for_unsupported_type(self):
        """_convert_object_reference should raise TypeError for unsupported types."""
        with self.assertRaises(TypeError):
            _convert_object_reference(12345)

    def test_raises_for_invalid_url(self):
        """_convert_object_reference should raise ValueError for invalid URL strings."""
        with self.assertRaises(ValueError):
            _convert_object_reference("not_a_url")


class TestSearchNeighborhood(unittest.TestCase):
    """Tests for sample, octant, quadrant, drillhole limits and wire schema on SearchNeighborhood."""

    LIMITS = {
        "max_empty_octants": 4,
        "max_samples_per_octant": 3,
        "max_empty_quadrants": 1,
        "max_samples_per_quadrant": 5,
        "max_samples_per_drillhole": 2,
        "max_drillholes": 6,
        "min_drillholes": 2,
        "drillhole_limit_scope": "octant",
    }

    def _search(self, max_samples: int = 24, **limits) -> SearchNeighborhood:
        return SearchNeighborhood(
            ellipsoid=Ellipsoid(ranges=EllipsoidRanges(major=200, semi_major=150, minor=100)),
            max_samples=max_samples,
            **limits,
        )

    def test_canonical_and_legacy_exports(self):
        from importlib import import_module

        for module_name in (
            "evo.compute.tasks",
            "evo.compute.tasks.geostatistics",
            "evo.compute.tasks.geostatistics.search",
        ):
            with self.subTest(module=module_name):
                module = import_module(module_name)
                self.assertIs(module.SearchNeighborhood, SearchNeighborhood)
                self.assertIs(module.SimpleSearchNeighborhood, SimpleSearchNeighborhood)
                self.assertFalse(issubclass(SearchNeighborhood, SimpleSearchNeighborhood))
                self.assertFalse(issubclass(SimpleSearchNeighborhood, SearchNeighborhood))

        for module_name in ("evo.compute.tasks.common", "evo.compute.tasks.common.search"):
            with self.subTest(legacy_module=module_name):
                module = import_module(module_name)
                self.assertIs(module.SearchNeighborhood, SearchNeighborhood)
                self.assertFalse(hasattr(module, "SimpleSearchNeighborhood"))

        plain_search = self._search(min_samples=4, min_drillholes=0, drillhole_limit_scope="global")
        coerced = SimpleSearchNeighborhood.model_validate(plain_search)
        self.assertIs(type(coerced), SimpleSearchNeighborhood)
        self.assertIs(coerced.ellipsoid, plain_search.ellipsoid)
        self.assertEqual((coerced.max_samples, coerced.min_samples), (24, 4))

    def test_limits_are_omitted_unless_set(self):
        search = self._search()
        self.assertIsNone(search.min_samples)
        self.assertIsNone(search.max_drillholes)
        self.assertIsNone(search.min_drillholes)
        self.assertIsNone(search.drillhole_limit_scope)
        wire = search.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(set(wire), {"ellipsoid", "max_samples"})

        simple = SimpleSearchNeighborhood(
            ellipsoid=Ellipsoid(ranges=EllipsoidRanges(major=200, semi_major=150, minor=100)),
            max_samples=24,
        )
        self.assertIsNone(simple.min_samples)
        self.assertEqual(
            set(simple.model_dump(mode="json", by_alias=True, exclude_none=True)), {"ellipsoid", "max_samples"}
        )

    def test_sample_limit_boundaries_are_accepted(self):
        single = self._search(max_samples=1).model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(single["max_samples"], 1)
        self.assertNotIn("min_samples", single)

        for max_samples, min_samples in [(1, 1), (20, 1), (20, 20)]:
            with self.subTest(max_samples=max_samples, min_samples=min_samples):
                dumped = self._search(max_samples=max_samples, min_samples=min_samples).model_dump(mode="json")
                self.assertEqual(dumped["max_samples"], max_samples)
                self.assertEqual(dumped["min_samples"], min_samples)

    def test_invalid_sample_limits_are_refused(self):
        ellipsoid = Ellipsoid(ranges=EllipsoidRanges(major=200, semi_major=150, minor=100))
        for cls in (SimpleSearchNeighborhood, SearchNeighborhood):
            for kwargs in [
                {"max_samples": 0},
                {"max_samples": -1},
                {"max_samples": 20, "min_samples": 0},
                {"max_samples": 20, "min_samples": -1},
                {"max_samples": 20, "min_samples": 21},
                {"max_samples": 1, "min_samples": 2},
            ]:
                with self.subTest(cls=cls.__name__, **kwargs), self.assertRaises(ValidationError):
                    cls(ellipsoid=ellipsoid, **kwargs)

    def test_limits_are_sent_when_set(self):
        dumped = self._search(**self.LIMITS).model_dump(mode="json")
        self.assertEqual({name: dumped[name] for name in self.LIMITS}, self.LIMITS)

    def test_zero_empty_sectors_is_sent(self):
        dumped = self._search(max_empty_octants=0, max_empty_quadrants=0).model_dump(mode="json")
        self.assertEqual(dumped["max_empty_octants"], 0)
        self.assertEqual(dumped["max_empty_quadrants"], 0)

    def test_limits_outside_the_service_bounds_are_refused(self):
        for name, value in [
            ("max_empty_octants", -1),
            ("max_empty_octants", 9),
            ("max_empty_quadrants", -1),
            ("max_empty_quadrants", 5),
            ("max_samples_per_octant", 0),
            ("max_samples_per_quadrant", 0),
            ("max_samples_per_drillhole", 0),
            ("max_drillholes", 0),
            ("max_drillholes_per_estimate", 0),
            ("min_drillholes", -1),
            ("min_drillholes_per_estimate", -1),
            ("drillhole_limit_scope", "sector"),
            ("unexpected_field", 1),
        ]:
            with self.subTest(name=name, value=value), self.assertRaises(ValidationError):
                self._search(**{name: value})

    def test_max_drillholes_backwards_compatibility(self):
        via_canonical = self._search(max_drillholes=6)
        self.assertEqual(via_canonical.max_drillholes, 6)
        self.assertEqual(via_canonical.max_drillholes_per_estimate, 6)
        dumped_canonical = via_canonical.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(dumped_canonical["max_drillholes"], 6)
        self.assertNotIn("max_drillholes_per_estimate", dumped_canonical)

        via_legacy = self._search(max_drillholes_per_estimate=6)
        self.assertEqual(via_legacy.max_drillholes, 6)
        self.assertEqual(via_legacy.max_drillholes_per_estimate, 6)
        dumped_legacy = via_legacy.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(dumped_legacy["max_drillholes"], 6)
        self.assertNotIn("max_drillholes_per_estimate", dumped_legacy)

        with self.assertRaises(AttributeError):
            via_canonical.max_drillholes_per_estimate = 4  # type: ignore[misc]

    def test_both_drillhole_alias_spellings_merge_when_equal(self):
        ellipsoid = Ellipsoid(ranges=EllipsoidRanges(major=200, semi_major=150, minor=100))
        for both, field, value in [
            ({"max_drillholes": 6, "max_drillholes_per_estimate": 6}, "max_drillholes", 6),
            ({"min_drillholes": 2, "min_drillholes_per_estimate": 2}, "min_drillholes", 2),
        ]:
            with self.subTest(**both):
                search = SearchNeighborhood.model_validate({"ellipsoid": ellipsoid, "max_samples": 24, **both})
                self.assertEqual(getattr(search, field), value)

        for both in [
            {"max_drillholes": 6, "max_drillholes_per_estimate": 4},
            {"min_drillholes": 0, "min_drillholes_per_estimate": 2},
        ]:
            with self.subTest(**both), self.assertRaisesRegex(ValidationError, "Conflicting values"):
                SearchNeighborhood.model_validate({"ellipsoid": ellipsoid, "max_samples": 24, **both})

    def test_min_drillholes_is_omitted_only_when_unset(self):
        for kwargs in [{}, {"min_drillholes": None}]:
            with self.subTest(**kwargs):
                dumped = self._search(**kwargs).model_dump(mode="json", by_alias=True, exclude_none=True)
                self.assertNotIn("min_drillholes", dumped)

        for kwargs, expected in [
            ({"min_drillholes": 0}, 0),
            ({"min_drillholes_per_estimate": 0}, 0),
            ({"min_drillholes": 3}, 3),
            ({"min_drillholes_per_estimate": 3}, 3),
        ]:
            with self.subTest(**kwargs):
                dumped = self._search(**kwargs).model_dump(mode="json", by_alias=True, exclude_none=True)
                self.assertEqual(dumped["min_drillholes"], expected)
                self.assertNotIn("min_drillholes_per_estimate", dumped)

    def test_drillhole_limit_scope_is_sent_as_given_and_sectors_require_samples_per_drillhole(self):
        dumped = self._search().model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertNotIn("drillhole_limit_scope", dumped)
        dumped = self._search(drillhole_limit_scope="global").model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(dumped["drillhole_limit_scope"], "global")

        for scope in ("quadrant", "octant"):
            with self.subTest(scope=scope):
                with self.assertRaisesRegex(ValidationError, "requires max_samples_per_drillhole"):
                    self._search(drillhole_limit_scope=scope)

                dumped = self._search(max_samples_per_drillhole=2, drillhole_limit_scope=scope).model_dump(
                    mode="json", by_alias=True, exclude_none=True
                )
                self.assertEqual(dumped["drillhole_limit_scope"], scope)
                self.assertEqual(dumped["max_samples_per_drillhole"], 2)

    def test_contradictory_neighborhood_bounds_are_rejected(self):
        valid_cases = [
            {"max_samples": 8, "min_samples": 8, "max_samples_per_octant": 1},
            {"max_samples": 8, "min_samples": 8, "max_samples_per_quadrant": 2},
            {"max_samples": 20, "min_drillholes": 4, "max_drillholes": 4},
            {"max_samples": 6, "min_samples": 6, "max_drillholes": 3, "max_samples_per_drillhole": 2},
            {
                "max_samples": 24,
                "min_samples": 16,
                "max_drillholes": 2,
                "max_samples_per_drillhole": 2,
                "drillhole_limit_scope": "quadrant",
            },
            {
                "max_samples": 32,
                "min_samples": 32,
                "max_drillholes": 2,
                "max_samples_per_drillhole": 2,
                "drillhole_limit_scope": "octant",
            },
            {"max_samples": 8, "max_empty_octants": 0, "max_samples_per_quadrant": 2},
            {
                "max_samples": 16,
                "max_empty_octants": 0,
                "max_drillholes": 2,
                "max_samples_per_drillhole": 2,
                "drillhole_limit_scope": "quadrant",
            },
            {"max_samples": 4, "max_empty_quadrants": 0, "max_drillholes": 2, "max_samples_per_drillhole": 2},
        ]
        for kwargs in valid_cases:
            with self.subTest(valid=kwargs):
                self._search(**kwargs)

        invalid_cases = [
            {"max_samples": 20, "min_samples": 9, "max_samples_per_octant": 1},
            {"max_samples": 20, "min_samples": 9, "max_samples_per_quadrant": 2},
            {"max_samples": 20, "min_samples": 7, "max_drillholes": 3, "max_samples_per_drillhole": 2},
            {
                "max_samples": 24,
                "min_samples": 17,
                "max_drillholes": 2,
                "max_samples_per_drillhole": 2,
                "drillhole_limit_scope": "quadrant",
            },
            {
                "max_samples": 40,
                "min_samples": 33,
                "max_drillholes": 2,
                "max_samples_per_drillhole": 2,
                "drillhole_limit_scope": "octant",
            },
            {"max_samples": 20, "min_drillholes": 5, "max_drillholes": 4},
            {"max_samples": 4, "min_drillholes": 5},
            {"max_samples": 20, "min_drillholes": 9, "max_samples_per_octant": 1},
            {"max_samples": 20, "min_drillholes": 9, "max_samples_per_quadrant": 2},
            {"max_samples": 5, "max_empty_octants": 2},
            {"max_samples": 20, "max_empty_octants": 0, "max_samples_per_quadrant": 1},
            {"max_samples": 20, "max_empty_octants": 0, "max_drillholes": 2, "max_samples_per_drillhole": 2},
            {"max_samples": 3, "max_empty_quadrants": 0},
            {"max_samples": 20, "max_empty_quadrants": 0, "max_drillholes": 1, "max_samples_per_drillhole": 3},
        ]
        for kwargs in invalid_cases:
            with self.subTest(invalid=kwargs), self.assertRaises(ValidationError):
                self._search(**kwargs)

    def test_model_json_schema_describes_wire_payload_and_round_trips(self):
        expected_fields = {
            "ellipsoid",
            "max_samples",
            "min_samples",
            "max_empty_octants",
            "max_samples_per_octant",
            "max_empty_quadrants",
            "max_samples_per_quadrant",
            "max_samples_per_drillhole",
            "max_drillholes",
            "min_drillholes",
            "drillhole_limit_scope",
        }
        for mode in ("validation", "serialization"):
            with self.subTest(mode=mode):
                simple_schema = SimpleSearchNeighborhood.model_json_schema(mode=mode)
                self.assertEqual(set(simple_schema["properties"]), {"ellipsoid", "max_samples", "min_samples"})
                self.assertEqual(simple_schema["required"], ["ellipsoid", "max_samples"])
                self.assertFalse(simple_schema["additionalProperties"])

                schema = SearchNeighborhood.model_json_schema(mode=mode)
                self.assertEqual(set(schema["properties"]), expected_fields)
                self.assertEqual(schema["required"], ["ellipsoid", "max_samples"])
                self.assertFalse(schema["additionalProperties"])
                self.assertEqual(schema["properties"]["ellipsoid"]["$ref"], "#/$defs/Ellipsoid")
                ellipsoid_schema = schema["$defs"]["Ellipsoid"]
                self.assertEqual(ellipsoid_schema["required"], ["ellipsoid_ranges"])
                self.assertIn("ellipsoid_ranges", ellipsoid_schema["properties"])
                self.assertIn("rotation", ellipsoid_schema["properties"])
                self.assertNotIn("ranges", ellipsoid_schema["properties"])
                self.assertNotIn("_rotation", ellipsoid_schema["properties"])
                self.assertEqual(
                    set(schema["$defs"]["EllipsoidRanges"]["properties"]),
                    {"major", "semi_major", "minor"},
                )

        original = SearchNeighborhood(
            ellipsoid=Ellipsoid(
                ranges=EllipsoidRanges(major=200.0, semi_major=150.0, minor=100.0),
                rotation=Rotation(dip_azimuth=45.0, dip=30.0, pitch=15.0),
            ),
            max_samples=24,
            **self.LIMITS,
        )
        wire = original.model_dump(mode="json", by_alias=True, exclude_none=True)
        round_tripped = SearchNeighborhood.model_validate(wire)
        self.assertEqual(round_tripped.model_dump(mode="json", by_alias=True, exclude_none=True), wire)

        from_attr_dict = SearchNeighborhood.model_validate(
            {
                "ellipsoid": {"ranges": {"major": 200.0, "semi_major": 150.0, "minor": 100.0}},
                "max_samples": 20,
            }
        )
        self.assertEqual(from_attr_dict.ellipsoid.ranges.major, 200.0)

        for bad_ellipsoid in [
            {
                "ellipsoid_ranges": {"major": 200.0, "semi_major": 150.0, "minor": 100.0},
                "ranges": {"major": 100.0, "semi_major": 150.0, "minor": 100.0},
            },
            {"ellipsoid_ranges": None},
            {"ellipsoid_ranges": {"major": 200.0, "semi_major": 150.0, "minor": 100.0}, "rotation": "none"},
            {1: 2},
        ]:
            with self.subTest(bad_ellipsoid=bad_ellipsoid), self.assertRaises(ValidationError):
                SearchNeighborhood.model_validate({"ellipsoid": bad_ellipsoid, "max_samples": 20})


class TestRunTasksDispatch(unittest.IsolatedAsyncioTestCase):
    """Tests that run_tasks dispatches to concrete runner subclasses, not abstract TaskRunner."""

    async def test_run_tasks_dispatches_to_registered_runner(self):
        """run_tasks should use the registered runner subclass, not TaskRunner directly."""
        mock_context, _ = _mock_kriging_context()
        mock_params = MagicMock(spec=KrigingParameters)
        mock_params.model_dump.return_value = {"source": {}, "target": {}}

        with (
            patch(
                "evo.compute.tasks.common.runner._registry.get_runner_for_params",
                return_value=KrigingRunner,
            ),
            patch(
                "evo.compute.tasks.common.runner.JobClient.submit",
                new_callable=AsyncMock,
                return_value=_mock_kriging_job(),
            ),
        ):
            results = await run_tasks(mock_context, [mock_params])

        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], KrigingResult)

    async def test_run_tasks_multiple_parameters(self):
        """run_tasks should handle multiple parameters and return results in order."""
        mock_context, _ = _mock_kriging_context()
        params_list = []
        for _ in range(3):
            p = MagicMock(spec=KrigingParameters)
            p.model_dump.return_value = {"source": {}, "target": {}}
            params_list.append(p)

        with (
            patch(
                "evo.compute.tasks.common.runner._registry.get_runner_for_params",
                return_value=KrigingRunner,
            ),
            patch(
                "evo.compute.tasks.common.runner.JobClient.submit",
                new_callable=AsyncMock,
                return_value=_mock_kriging_job(),
            ),
        ):
            results = await run_tasks(mock_context, params_list)

        self.assertEqual(len(results), 3)
        for result in results:
            self.assertIsInstance(result, KrigingResult)

    async def test_run_tasks_empty_list_returns_empty(self):
        """run_tasks should return an empty list for empty parameters."""
        mock_context, _ = _mock_kriging_context()
        results = await run_tasks(mock_context, [])
        self.assertEqual(results, [])

    async def test_run_tasks_raises_for_unregistered_type(self):
        """run_tasks should raise TypeError for unregistered parameter types."""
        mock_context, _ = _mock_kriging_context()

        class UnknownParams:
            pass

        with self.assertRaises(TypeError):
            await run_tasks(mock_context, [UnknownParams()])


class TestRunReturnsTaskResultList(unittest.IsolatedAsyncioTestCase):
    """Tests that the public run() function returns TaskResultList for multi-param calls."""

    async def test_run_single_returns_bare_result(self):
        """run() with a single param should return a bare result, not TaskResultList."""
        mock_context, _ = _mock_kriging_context()
        mock_params = MagicMock(spec=KrigingParameters)
        mock_params.model_dump.return_value = {"source": {}, "target": {}}

        with (
            patch(
                "evo.compute.tasks.common.runner._registry.get_runner_for_params",
                return_value=KrigingRunner,
            ),
            patch(
                "evo.compute.tasks.common.runner.JobClient.submit",
                new_callable=AsyncMock,
                return_value=_mock_kriging_job(),
            ),
        ):
            result = await run(mock_context, mock_params)

        self.assertIsInstance(result, KrigingResult)
        self.assertNotIsInstance(result, TaskResultList)

    async def test_run_list_returns_task_result_list(self):
        """run() with a list of params should return a TaskResultList."""
        mock_context, _ = _mock_kriging_context()
        params_list = []
        for _ in range(3):
            p = MagicMock(spec=KrigingParameters)
            p.model_dump.return_value = {"source": {}, "target": {}}
            params_list.append(p)

        with (
            patch(
                "evo.compute.tasks.common.runner._registry.get_runner_for_params",
                return_value=KrigingRunner,
            ),
            patch(
                "evo.compute.tasks.common.runner.JobClient.submit",
                new_callable=AsyncMock,
                return_value=_mock_kriging_job(),
            ),
        ):
            results = await run(mock_context, params_list)

        self.assertIsInstance(results, TaskResultList)
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIsInstance(r, KrigingResult)

    async def test_run_empty_list_returns_task_result_list(self):
        """run() with an empty list should return an empty TaskResultList."""
        mock_context, _ = _mock_kriging_context()
        results = await run(mock_context, [])
        self.assertIsInstance(results, TaskResultList)
        self.assertEqual(len(results), 0)


class TestTaskResultList(unittest.TestCase):
    """Tests for TaskResultList list-like container."""

    def _make_mock_result(self, target_name="Grid", attribute_name="attr", message="ok"):
        r = MagicMock()
        r.TASK_DISPLAY_NAME = "Kriging"
        r.target_name = target_name
        r.attribute_name = attribute_name
        r.message = message
        return r

    def test_len(self):
        results = TaskResultList([self._make_mock_result() for _ in range(3)])
        self.assertEqual(len(results), 3)

    def test_len_empty(self):
        results = TaskResultList([])
        self.assertEqual(len(results), 0)

    def test_getitem_int(self):
        items = [self._make_mock_result(target_name=f"G{i}") for i in range(3)]
        results = TaskResultList(items)
        self.assertIs(results[0], items[0])
        self.assertIs(results[2], items[2])
        self.assertIs(results[-1], items[-1])

    def test_getitem_slice(self):
        items = [self._make_mock_result(target_name=f"G{i}") for i in range(5)]
        results = TaskResultList(items)
        sliced = results[1:3]
        self.assertEqual(len(sliced), 2)
        self.assertIs(sliced[0], items[1])

    def test_iter(self):
        items = [self._make_mock_result() for _ in range(3)]
        results = TaskResultList(items)
        self.assertEqual(list(results), items)

    def test_bool_true(self):
        results = TaskResultList([self._make_mock_result()])
        self.assertTrue(results)

    def test_bool_false(self):
        results = TaskResultList([])
        self.assertFalse(results)

    def test_repr_with_results(self):
        results = TaskResultList([self._make_mock_result() for _ in range(2)])
        self.assertEqual(repr(results), "TaskResultList([2 Kriging result(s)])")

    def test_repr_empty(self):
        results = TaskResultList([])
        self.assertEqual(repr(results), "TaskResultList([])")

    def test_str_with_results(self):
        items = [
            self._make_mock_result(target_name="Grid A", attribute_name="cu_est"),
            self._make_mock_result(target_name="Grid B", attribute_name="au_est"),
        ]
        results = TaskResultList(items)
        s = str(results)
        self.assertIn("2 Kriging Result(s)", s)
        self.assertIn("Grid A", s)
        self.assertIn("cu_est", s)
        self.assertIn("Grid B", s)
        self.assertIn("au_est", s)

    def test_str_empty(self):
        results = TaskResultList([])
        self.assertEqual(str(results), "No results")


if __name__ == "__main__":
    unittest.main()
