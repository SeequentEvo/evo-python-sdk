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

"""Cross-validation compute task client.

This module provides typed models for running the cross-validation task
(``geostatistics/cross-validation``). Cross-validation holds samples out of the
source data, re-estimates them at their own locations from the remaining
samples, writes the estimates back onto the source object, and returns summary
statistics comparing the estimates with the known values.

Each run chooses:

- ``validation`` (:data:`ValidationStrategy`) — what is held out: ``"sample"``
  holds out each sample and any coincident samples, and ``"drillhole"`` holds
  out every sample sharing one drillhole ID (this needs a
  :class:`~evo.objects.typed.DownholeIntervals` source).
- ``estimator`` (:data:`CrossValidationEstimator`) — how held-out locations are
  re-estimated: :class:`KrigingEstimator`, :class:`KNNEstimator`, or
  :class:`IDWEstimator`. To cross-validate settings you already use for the
  kriging, IDW, or KNN task, pass those task parameters to
  :meth:`CrossValidationParameters.from_estimation` instead.
- ``outputs`` — the attribute that receives each sample's estimate. Use
  :class:`CrossValidationOutputs` to also write the signed error.

Example — Cross-validate the settings of a kriging run::

    >>> from evo.compute.tasks import SearchNeighborhood, run
    >>> from evo.compute.tasks.geostatistics.cross_validation import CrossValidationParameters
    >>> from evo.compute.tasks.geostatistics.kriging import KrigingParameters
    >>>
    >>> kriging_params = KrigingParameters(
    ...     source=pointset.attributes["grade"],
    ...     target=block_model.attributes["grade_ok"],
    ...     variogram=variogram,
    ...     neighborhood=SearchNeighborhood(ellipsoid=ellipsoid, max_samples=20),
    ... )
    >>> cv_params = CrossValidationParameters.from_estimation(kriging_params, validation="sample", outputs="grade_cv")
    >>> result = await run(manager, cv_params, preview_flags=["geostatistics-preview"])
    >>> result.statistics.root_mean_squared_error

Example — Leave-one-drillhole-out cross-validation of IDW settings::

    >>> from evo.compute.tasks.geostatistics.cross_validation import CrossValidationParameters, IDWEstimator
    >>>
    >>> params = CrossValidationParameters(
    ...     source=downhole_intervals.attributes["grade"],
    ...     validation="drillhole",
    ...     estimator=IDWEstimator(
    ...         neighborhood=SearchNeighborhood(ellipsoid=ellipsoid, max_samples=24, max_samples_per_drillhole=4),
    ...         power=2.0,
    ...     ),
    ...     outputs="grade_idw_cv",
    ... )
    >>> result = await run(manager, params, preview_flags=["geostatistics-preview"])
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal, Protocol, TypeAlias, runtime_checkable

import pandas as pd
from evo.common import IContext, IFeedback
from evo.objects import ObjectSchema
from evo.objects.typed import (
    BaseObject,
    BaseSpatialObject,
    BlockModel,
    DownholeIntervals,
    Variogram,
    object_from_reference,
)
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from ..common import (
    AnySourceAttribute,
    CreateAttribute,
    Filter,
    GeoscienceObjectReference,
    OutputTarget,
    SourceTargetTaskParameters,
    TaskInputModel,
    UpdateAttribute,
    attribute_spec,
    extract_typed_object,
    object_identity,
    object_matches_reference,
    resolve_output_target,
    validate_object_role,
)
from ..common.models import _active_drillhole_limits, _check_distinct_output_attributes
from ..common.results import TaskAttribute
from ..common.runner import TaskRunner
from ..common.source_target import AnyTypedAttribute
from .idw import IDWParameters
from .knn import KNNParameters
from .kriging import KrigingDiagnostics, KrigingDiagnosticsResult, KrigingParameters, OrdinaryKriging, SimpleKriging
from .search import SearchNeighborhood

__all__ = [
    "CrossValidationEstimator",
    "CrossValidationOutputs",
    "CrossValidationParameters",
    "CrossValidationResult",
    "CrossValidationResultModel",
    "CrossValidationRunner",
    "CrossValidationSourceResult",
    "CrossValidationStatistics",
    "IDWEstimator",
    "KNNEstimator",
    "KrigingCrossValidationStatistics",
    "KrigingEstimator",
    "LeaveOneDrillholeOut",
    "LeaveOneSampleOut",
    "ValidationStrategy",
]


# =============================================================================
# Validation Strategy Tagged Union
# =============================================================================


class LeaveOneSampleOut(TaskInputModel):
    """Hold out each sample and any samples coincident with its location.

    Estimates every selected sample in one pass, excluding the sample's own
    location (including coincident samples strictly closer than ``1e-8`` world
    units) before applying neighbour quotas.

    Example::

        >>> validation = LeaveOneSampleOut()
    """

    type: Literal["sample"] = "sample"
    """Discriminator selecting leave-one-sample-out validation."""


class LeaveOneDrillholeOut(TaskInputModel):
    """Hold out one drillhole at a time, estimating its samples from the remaining holes.

    Requires a :class:`~evo.objects.typed.DownholeIntervals` source object to
    supply drillhole IDs. Each query excludes every sample sharing its drillhole
    ID before neighbour quotas are applied, while keeping samples from other
    holes eligible.

    Example::

        >>> validation = LeaveOneDrillholeOut()
    """

    type: Literal["drillhole"] = "drillhole"
    """Discriminator selecting leave-one-drillhole-out validation."""


ValidationStrategy: TypeAlias = Annotated[
    LeaveOneSampleOut | LeaveOneDrillholeOut,
    Field(discriminator="type"),
]
"""How samples are held out while they are re-estimated.

:class:`CrossValidationParameters` takes it by name, or as the matching model:

- ``"sample"`` (:class:`LeaveOneSampleOut`) — re-estimate each sample from all the others, also
  holding out any samples at the same location. Works with every supported source object.
- ``"drillhole"`` (:class:`LeaveOneDrillholeOut`) — re-estimate each drillhole's samples from the
  other drillholes only. Samples next to each other in the same hole are usually strongly
  correlated, so this gives a more realistic check for drillhole data. Requires a
  :class:`~evo.objects.typed.DownholeIntervals` source object.

Example::

    >>> params = CrossValidationParameters(..., validation="sample")
    >>> params = CrossValidationParameters(..., validation="drillhole")
"""


# =============================================================================
# Estimator Tagged Union
# =============================================================================


class KrigingEstimator(TaskInputModel):
    """Re-estimate held-out locations using simple or ordinary kriging.

    Carries the variogram, kriging method, search neighborhood, and optional
    per-sample :class:`~evo.compute.tasks.geostatistics.kriging.KrigingDiagnostics`
    written onto the source object alongside the cross-validated estimate.

    Example::

        >>> from evo.compute.tasks import KrigingDiagnostics, SearchNeighborhood
        >>> from evo.compute.tasks.geostatistics.kriging import KrigingMethod
        >>>
        >>> estimator = KrigingEstimator(
        ...     variogram=variogram,
        ...     neighborhood=SearchNeighborhood(ellipsoid=ellipsoid, max_samples=20),
        ...     kriging_method=KrigingMethod.ORDINARY,
        ...     diagnostics=KrigingDiagnostics(kriging_variance=True, num_samples=True),
        ... )
    """

    type: Literal["kriging"] = "kriging"
    """Discriminator selecting the kriging estimator."""

    variogram: GeoscienceObjectReference
    """Model of the covariance within the domain (Variogram object or reference URL)."""

    neighborhood: SearchNeighborhood
    """Search neighborhood deciding which remaining samples estimate each held-out location."""

    kriging_method: SimpleKriging | OrdinaryKriging = Field(default_factory=OrdinaryKriging, discriminator="type")
    """The kriging method to use. Defaults to ordinary kriging."""

    diagnostics: KrigingDiagnostics | None = None
    """Optional extra per-sample attributes to write onto the source object.

    For example the kriging variance, slope of regression, or number of samples used for each
    estimate, to check how the kriging setup behaves sample by sample. The summary
    :class:`KrigingCrossValidationStatistics` are returned whether or not you request these.
    """

    @field_validator("variogram", mode="before")
    @classmethod
    def _check_variogram_object(cls, value: Any) -> Any:
        validate_object_role("variogram", value, (Variogram,))
        return value


class KNNEstimator(TaskInputModel):
    """Re-estimate held-out locations with the arithmetic mean of their nearest neighbours.

    Example::

        >>> estimator = KNNEstimator(
        ...     neighborhood=SearchNeighborhood(ellipsoid=ellipsoid, max_samples=12),
        ... )
    """

    type: Literal["knn"] = "knn"
    """Discriminator selecting the k-nearest-neighbour estimator."""

    neighborhood: SearchNeighborhood
    """Search neighborhood deciding which remaining samples estimate each held-out location."""


class IDWEstimator(TaskInputModel):
    """Re-estimate held-out locations using inverse-distance weighting.

    Example::

        >>> estimator = IDWEstimator(
        ...     neighborhood=SearchNeighborhood(ellipsoid=ellipsoid, max_samples=20),
        ...     power=2.0,
        ... )
    """

    type: Literal["idw"] = "idw"
    """Discriminator selecting the inverse-distance-weighting estimator."""

    neighborhood: SearchNeighborhood
    """Search neighborhood deciding which remaining samples estimate each held-out location."""

    power: float = Field(gt=0.0, allow_inf_nan=False, strict=True)
    """Distance-weighting exponent (must be strictly positive, e.g. ``1.0`` or ``2.0``)."""


CrossValidationEstimator: TypeAlias = Annotated[
    KrigingEstimator | KNNEstimator | IDWEstimator,
    Field(discriminator="type"),
]
"""Tagged union of supported cross-validation estimators."""


# =============================================================================
# Output Specifications
# =============================================================================

_FLOAT_ATTRIBUTE_TYPES: frozenset[str] = frozenset({"scalar", "Float64"})
"""Attribute types that can hold the estimate and error values, on geoscience objects and block models."""


def _claim_cross_validation_attribute(claimed: dict[str, str], attribute: str, output: str) -> None:
    """Record that ``output`` writes to ``attribute``, raising if another output already does."""
    if attribute in claimed:
        raise ValueError(
            f"{claimed[attribute]} and {output} both write to the attribute {attribute!r}. "
            "Every cross-validation output needs its own attribute."
        )
    claimed[attribute] = output


class CrossValidationOutputs(TaskInputModel):
    """Per-sample attributes written back onto the source object.

    Only ``estimate`` is required. ``CrossValidationParameters(outputs="cv_estimate")`` is
    shorthand for ``CrossValidationParameters(outputs=CrossValidationOutputs(estimate="cv_estimate"))``,
    so use this class directly when you also want the signed error written.

    Both ``estimate`` and ``error`` accept:

    - a ``str`` — create a new attribute with that name.
    - a typed attribute from the source object — update it if it already exists
      (must be a floating-point attribute), otherwise create it.
    - a :class:`~evo.compute.tasks.common.CreateAttribute` or
      :class:`~evo.compute.tasks.common.UpdateAttribute` for explicit control.

    Samples that produced no valid estimate carry ``NaN`` in the written
    ``estimate`` and ``error`` attributes. The ``error`` attribute stores the
    signed error ``estimate - true``, so a positive value is an overestimate.

    Example::

        >>> outputs = CrossValidationOutputs(
        ...     estimate="cv_estimate",
        ...     error="cv_error",
        ... )
    """

    _source_objects: dict[str, str] = PrivateAttr(default_factory=dict)
    """The object each typed attribute came from, checked against the cross-validation source."""

    _source_parents: dict[str, Any] = PrivateAttr(default_factory=dict)
    """The parent object of each typed attribute, used for path/UUID equivalence checks."""

    _attribute_names: dict[str, str] = PrivateAttr(default_factory=dict)
    """The name of each typed attribute, which an update reference does not carry."""

    estimate: Annotated[CreateAttribute | UpdateAttribute, Field(discriminator="operation")]
    """Attribute to create or update on the source object with each sample's cross-validated estimate."""

    error: Annotated[CreateAttribute | UpdateAttribute, Field(discriminator="operation")] | None = None
    """Optional attribute to create or update with the signed error (``estimate - true``)."""

    @field_validator("estimate", "error", mode="before")
    @classmethod
    def _resolve_attribute(cls, value: Any, info: ValidationInfo) -> Any:
        """Expand a name or typed attribute into an attribute specification."""
        if isinstance(value, str):
            return CreateAttribute(name=value)
        if isinstance(value, AnyTypedAttribute) and value.exists and value.attribute_type not in _FLOAT_ATTRIBUTE_TYPES:
            raise ValueError(
                f"Output {info.field_name!r} writes floating-point values, so it cannot update {value.name!r}, "
                f"which is a {value.attribute_type} attribute. Pass a name to create a new attribute instead."
            )
        return attribute_spec(value)

    @model_validator(mode="wrap")
    @classmethod
    def _remember_typed_attributes_and_check_duplicates(
        cls, data: Any, handler: ValidatorFunctionWrapHandler
    ) -> CrossValidationOutputs:
        names: dict[str, str] = {}
        sources: dict[str, str] = {}
        parents: dict[str, Any] = {}
        if isinstance(data, Mapping):
            for field, value in data.items():
                if isinstance(value, AnyTypedAttribute):
                    names[field] = value.name
                    if value._obj is not None:
                        parents[field] = value._obj
                        sources[field] = str(value._obj.metadata.url)

        outputs = handler(data)
        outputs._attribute_names.update(names)
        outputs._source_objects.update(sources)
        outputs._source_parents.update(parents)

        if outputs.error is not None:
            claimed_names: dict[str, str] = {}
            claimed_references: dict[str, str] = {}
            for field in ("estimate", "error"):
                spec = getattr(outputs, field)
                label = f"output {field!r}"
                name = spec.name if isinstance(spec, CreateAttribute) else outputs._attribute_names.get(field)
                if name is not None:
                    _claim_cross_validation_attribute(claimed_names, name, label)
                if isinstance(spec, UpdateAttribute):
                    _claim_cross_validation_attribute(claimed_references, spec.reference, label)

        return outputs


# =============================================================================
# Cross-Validation Parameters
# =============================================================================


class CrossValidationParameters(SourceTargetTaskParameters):
    """Parameters for the ``geostatistics/cross-validation`` compute task.

    To cross-validate settings you already use for the kriging, IDW, or KNN task, build these
    parameters with :meth:`from_estimation`.

    Example — cross-validate kriging settings on the samples of one domain::

        >>> from evo.compute.tasks import Filter, FilterCondition, SearchNeighborhood, run
        >>> from evo.compute.tasks.geostatistics.cross_validation import (
        ...     CrossValidationParameters,
        ...     KrigingEstimator,
        ... )
        >>>
        >>> params = CrossValidationParameters(
        ...     source=pointset.attributes["Cu_pct"],
        ...     source_filter=Filter(
        ...         where=FilterCondition(
        ...             attribute=pointset.attributes["domain"],
        ...             operator="in",
        ...             values=["Early Diorite"],
        ...         ),
        ...     ),
        ...     validation="sample",
        ...     estimator=KrigingEstimator(
        ...         variogram=variogram,
        ...         neighborhood=SearchNeighborhood(ellipsoid=ellipsoid, max_samples=24),
        ...     ),
        ...     outputs="Cu_cv",
        ... )
        >>> result = await run(manager, params, preview_flags=["geostatistics-preview"])
    """

    _object_roles: ClassVar[Mapping[str, tuple[type, ...]]] = {"source": (BaseSpatialObject,)}
    _filter_bindings: ClassVar[tuple[tuple[str, str], ...]] = (("source_filter", "source"),)

    source: AnySourceAttribute
    """Source object and attribute containing the known sample values to cross-validate."""

    validation: ValidationStrategy
    """What is held out, ``"sample"`` or ``"drillhole"``. See :data:`ValidationStrategy`."""

    estimator: CrossValidationEstimator
    """Estimator configuration (:class:`KrigingEstimator`, :class:`KNNEstimator`, or :class:`IDWEstimator`)."""

    outputs: CrossValidationOutputs
    """Attribute on the source object to write each sample's estimate to.

    Accepts a name, a typed attribute, or a :class:`~evo.compute.tasks.common.CreateAttribute` or
    :class:`~evo.compute.tasks.common.UpdateAttribute`, the same as
    :attr:`CrossValidationOutputs.estimate`. Pass :class:`CrossValidationOutputs` to also write the
    signed error.
    """

    source_filter: Filter | None = Field(None, exclude=True)
    """Optional filter restricting cross-validation to a subset of the source samples.

    Excluded from top-level serialization and injected into ``source["filter"]``.
    """

    @classmethod
    def from_estimation(
        cls,
        params: KrigingParameters | IDWParameters | KNNParameters,
        *,
        validation: ValidationStrategy | Literal["sample", "drillhole"],
        outputs: CrossValidationOutputs | str | AnyTypedAttribute | CreateAttribute | UpdateAttribute,
    ) -> CrossValidationParameters:
        """Cross-validate the settings of a kriging, IDW, or KNN estimation.

        Uses the source, source filter, and search neighborhood of ``params``, plus the variogram and
        kriging method for kriging, or the power for IDW. The estimation target and its settings
        (``target``, ``target_filter``, ``block_discretization``, and kriging ``diagnostics``) are not
        used, because cross-validation writes its outputs back onto the source object.

        Args:
            params: The kriging, IDW, or KNN task parameters to cross-validate.
            validation: What is held out, ``"sample"`` or ``"drillhole"``.
            outputs: Attribute on the source object to write each sample's estimate to, or
                :class:`CrossValidationOutputs` to also write the signed error.

        Returns:
            Cross-validation parameters for the same samples and estimation settings as ``params``.

        Raises:
            TypeError: If ``params`` are not kriging, IDW, or KNN task parameters.

        Example::

            >>> kriging_params = KrigingParameters(
            ...     source=pointset.attributes["grade"],
            ...     target=block_model.attributes["grade_ok"],
            ...     variogram=variogram,
            ...     neighborhood=search,
            ... )
            >>> cv_params = CrossValidationParameters.from_estimation(
            ...     kriging_params, validation="sample", outputs="grade_cv"
            ... )
        """
        estimator: KrigingEstimator | KNNEstimator | IDWEstimator
        match params:
            case KrigingParameters():
                estimator = KrigingEstimator(
                    variogram=params.variogram,
                    neighborhood=params.neighborhood,
                    kriging_method=params.kriging_method,
                )
            case IDWParameters():
                estimator = IDWEstimator(neighborhood=params.neighborhood, power=params.power)
            case KNNParameters():
                estimator = KNNEstimator(neighborhood=params.neighborhood)
            case _:
                raise TypeError(
                    f"Cannot cross-validate {type(params).__name__}; "
                    "pass KrigingParameters, IDWParameters, or KNNParameters."
                )
        return cls.model_validate(
            {
                "source": params.source,
                "source_filter": params.source_filter,
                "validation": validation,
                "estimator": estimator,
                "outputs": outputs,
            }
        )

    @field_validator("validation", mode="before")
    @classmethod
    def _validation_from_name(cls, value: Any) -> Any:
        """Accept a strategy's name, ``"sample"`` or ``"drillhole"``, in place of its model."""
        if isinstance(value, str):
            return {"type": value}
        return value

    @field_validator("outputs", mode="before")
    @classmethod
    def _outputs_from_estimate(cls, value: Any) -> Any:
        """Accept just the estimate's attribute in place of :class:`CrossValidationOutputs`."""
        if isinstance(value, str | CreateAttribute | UpdateAttribute) or isinstance(value, AnyTypedAttribute):
            return {"estimate": value}
        return value

    def _source_object(self) -> BaseObject | None:
        """The typed source object, when one was supplied."""
        return extract_typed_object(self.source) or self._typed_objects.get(object_identity(self.source.object))

    def _written_attributes(self) -> list[tuple[str, CreateAttribute | UpdateAttribute, str | None]]:
        """Every attribute written onto the source object, as ``(label, specification, known name)``."""
        written: list[tuple[str, CreateAttribute | UpdateAttribute, str | None]] = [
            ("output 'estimate'", self.outputs.estimate, self.outputs._attribute_names.get("estimate")),
        ]
        if self.outputs.error is not None:
            written.append(("output 'error'", self.outputs.error, self.outputs._attribute_names.get("error")))
        diagnostics = self.estimator.diagnostics if isinstance(self.estimator, KrigingEstimator) else None
        if diagnostics is not None:
            written.extend(
                (f"diagnostic {field!r}", spec, diagnostics._attribute_names.get(field))
                for field in KrigingDiagnostics.model_fields
                if (spec := getattr(diagnostics, field)) is not None
            )
        return written

    @model_validator(mode="after")
    def _check_drillhole_source(self) -> CrossValidationParameters:
        """Drillhole validation, drillhole search limits, and the drillhole count diagnostic need drillhole IDs."""
        source_obj = self._source_object()
        if source_obj is None or isinstance(source_obj, DownholeIntervals):
            return self
        needs: list[str] = []
        if isinstance(self.validation, LeaveOneDrillholeOut):
            needs.append("validation='drillhole'")
        needs.extend(_active_drillhole_limits(self.estimator.neighborhood))
        diagnostics = self.estimator.diagnostics if isinstance(self.estimator, KrigingEstimator) else None
        if diagnostics is not None and diagnostics.num_drillholes is not None:
            needs.append("diagnostic 'num_drillholes'")
        if needs:
            raise ValueError(
                f"Cross-validation with {', '.join(needs)} needs a DownholeIntervals source object, "
                f"got {type(source_obj).__name__}."
            )
        return self

    @model_validator(mode="after")
    def _validate_cross_validation_outputs(self) -> CrossValidationParameters:
        source_object = self.source.object
        source_obj = self._source_object()

        def on_source(attribute_object: str, parent: Any) -> bool:
            if parent is not None:
                return object_matches_reference(parent, source_object, supplied_obj=source_obj)
            return object_identity(attribute_object) == object_identity(source_object)

        for field, attr_source in self.outputs._source_objects.items():
            if not on_source(attr_source, self.outputs._source_parents.get(field)):
                raise ValueError(
                    f"Output {field!r} references an attribute of a different object than the cross-validation "
                    f"source. Outputs are written onto the source object, {source_object}."
                )

        diagnostics = self.estimator.diagnostics if isinstance(self.estimator, KrigingEstimator) else None
        if diagnostics is not None:
            for field, attr_source in diagnostics._source_objects.items():
                if not on_source(attr_source, diagnostics._source_parents.get(field)):
                    raise ValueError(
                        f"Diagnostic {field!r} references an attribute of a different object than the "
                        f"cross-validation source. Diagnostics are written onto the source object, {source_object}."
                    )

        _check_distinct_output_attributes(
            object_identity(source_object),
            self._written_attributes(),
            task_name="cross-validation",
            target_obj=source_obj,
        )
        return self

    def output_targets(self) -> list[OutputTarget]:
        source_obj = self._source_object()
        return [
            resolve_output_target(self.source.object, spec, target_obj=source_obj, known_name=known_name)
            for _, spec, known_name in self._written_attributes()
        ]


# =============================================================================
# Cross-Validation Result Types
# =============================================================================


@runtime_checkable
class _ObjToDataframeProtocol(Protocol):
    async def to_dataframe(self, *keys: str, fb: IFeedback = ...) -> pd.DataFrame: ...


class CrossValidationStatistics(BaseModel):
    """Summary statistics comparing held-out true values with their estimates.

    Statistics are computed over samples that produced a valid estimate
    (``valid_count``). Samples without a valid estimate are counted in
    ``invalid_count``, carry ``NaN`` in the written attributes, and are excluded
    from the summary statistics. Any statistic that is undefined for the
    available valid samples (such as ``correlation`` when fewer than two samples
    are valid or variance is zero) is ``None``.
    """

    evaluated_count: int
    """Number of samples cross-validated after applying any source filter."""

    valid_count: int
    """Number of cross-validated samples that produced a finite estimate."""

    invalid_count: int
    """Number of cross-validated samples that produced no estimate."""

    mean_true: float | None
    """Mean of the held-out true values over the valid samples."""

    mean_estimate: float | None
    """Mean of the cross-validated estimates over the valid samples."""

    variance_true: float | None
    """Population variance of the held-out true values over the valid samples."""

    variance_estimate: float | None
    """Population variance of the cross-validated estimates over the valid samples."""

    mean_error: float | None
    """Mean of ``estimate - true``. Positive values indicate overestimation bias."""

    mean_absolute_error: float | None
    """Mean of ``|estimate - true|``."""

    mean_squared_error: float | None
    """Mean of ``(estimate - true) ** 2``."""

    root_mean_squared_error: float | None
    """Square root of ``mean_squared_error``, in the units of the estimated attribute."""

    error_variance: float | None
    """Population variance of ``estimate - true``."""

    correlation: float | None
    """Pearson correlation coefficient between true values and estimates, or ``None`` when undefined."""

    regression_slope: float | None
    """Slope of true values regressed on estimates, or ``None`` when undefined."""

    regression_intercept: float | None
    """Intercept of true values regressed on estimates, or ``None`` when ``regression_slope`` is ``None``."""


class KrigingCrossValidationStatistics(BaseModel):
    """Standardized error summary statistics returned for kriging cross-validation only.

    Computed over valid samples that also have a positive kriging variance
    (``standardized_count``). Absent (``None`` on the result) for KNN and IDW.
    """

    standardized_count: int
    """Number of valid samples with a positive kriging variance."""

    mean_kriging_variance: float | None
    """Mean kriging variance over the standardized samples, or ``None`` when ``standardized_count == 0``."""

    mean_standardized_error: float | None
    """Mean of ``(estimate - true) / sqrt(kriging_variance)``, or ``None`` when ``standardized_count == 0``."""

    standardized_error_variance: float | None
    """Population variance of the standardized error, or ``None`` when ``standardized_count == 0``."""


class CrossValidationSourceResult(BaseModel):
    """The source object updated with the per-sample cross-validation attributes."""

    reference: str
    """Reference URL to the updated source geoscience object."""

    name: str
    """Name of the source geoscience object."""

    description: str | None = None
    """Optional description of the source geoscience object."""

    schema_id: str
    """Schema identifier of the source geoscience object."""

    estimate: TaskAttribute
    """Attribute written with each sample's cross-validated estimate."""

    error: TaskAttribute | None = None
    """Attribute written with each sample's signed error, when requested."""

    diagnostics: KrigingDiagnosticsResult | None = None
    """Kriging diagnostic attributes written alongside the estimate, when requested."""


class CrossValidationResultModel(BaseModel):
    """Pydantic model for the raw cross-validation task result payload."""

    message: str
    """A message describing what happened in the task."""

    source: CrossValidationSourceResult
    """The source object updated with the cross-validation output attributes."""

    statistics: CrossValidationStatistics
    """Summary statistics comparing held-out true values with their estimates."""

    kriging_statistics: KrigingCrossValidationStatistics | None = None
    """Standardized kriging statistics (present for kriging only; ``None`` for KNN and IDW)."""


class CrossValidationResult:
    """Rich result object for the cross-validation task.

    Provides typed access to the updated source object, output attributes,
    kriging diagnostics, common summary statistics, and kriging-only
    standardized error statistics.
    """

    TASK_DISPLAY_NAME: ClassVar[str] = "Cross-Validation"

    def __init__(self, context: IContext, model: CrossValidationResultModel) -> None:
        self._context = context
        self._message = model.message
        self._source = model.source
        self._statistics = model.statistics
        self._kriging_statistics = model.kriging_statistics

    @property
    def message(self) -> str:
        """A message describing what happened in the task."""
        return self._message

    @property
    def source(self) -> CrossValidationSourceResult:
        """Metadata and written attribute references for the updated source object."""
        return self._source

    @property
    def source_name(self) -> str:
        """The name of the source object updated with cross-validation attributes."""
        return self._source.name

    @property
    def source_reference(self) -> str:
        """Reference URL to the updated source object."""
        return self._source.reference

    @property
    def estimate_attribute(self) -> TaskAttribute:
        """The attribute containing each sample's cross-validated estimate."""
        return self._source.estimate

    @property
    def estimate_name(self) -> str:
        """The name of the attribute containing each sample's cross-validated estimate."""
        return self._source.estimate.name

    @property
    def error_attribute(self) -> TaskAttribute | None:
        """The attribute containing each sample's signed error, or ``None`` if not requested."""
        return self._source.error

    @property
    def error_name(self) -> str | None:
        """The name of the signed-error attribute, or ``None`` if not requested."""
        if self._source.error is None:
            return None
        return self._source.error.name

    @property
    def diagnostics(self) -> dict[str, TaskAttribute]:
        """The kriging diagnostic attributes that were written, keyed by diagnostic name.

        Empty when no diagnostics were requested or when the estimator is KNN or IDW.
        """
        diagnostics = self._source.diagnostics
        if diagnostics is None:
            return {}
        return {
            name: attribute
            for name in type(diagnostics).model_fields
            if (attribute := getattr(diagnostics, name)) is not None
        }

    @property
    def statistics(self) -> CrossValidationStatistics:
        """Summary statistics comparing held-out true values with their estimates."""
        return self._statistics

    @property
    def kriging_statistics(self) -> KrigingCrossValidationStatistics | None:
        """Kriging standardized error statistics, or ``None`` for KNN and IDW."""
        return self._kriging_statistics

    @property
    def schema(self) -> ObjectSchema:
        """The schema type of the source object (e.g., ``'pointset'`` or ``'downhole-intervals'``)."""
        return ObjectSchema.from_id(self._source.schema_id)

    async def get_source_object(self) -> BaseObject:
        """Load and return the updated source geoscience object."""
        return await object_from_reference(self._context, self._source.reference)

    async def to_dataframe(self, *columns: str) -> pd.DataFrame:
        """Load the updated source object and return its data as a DataFrame.

        Args:
            *columns: Optional column names to select. If omitted, returns all columns.

        Returns:
            A pandas DataFrame containing the source data and written cross-validation attributes.

        Raises:
            TypeError: If the source object type does not support DataFrame export.
        """
        source_obj = await self.get_source_object()
        if isinstance(source_obj, BlockModel):
            return await source_obj.to_dataframe(columns=list(columns) if columns else None)
        if isinstance(source_obj, _ObjToDataframeProtocol):
            return await source_obj.to_dataframe(*columns)
        raise TypeError(
            f"Don't know how to get DataFrame from {type(source_obj).__name__}. "
            "Use get_source_object() and access the data manually."
        )

    def __str__(self) -> str:
        lines = [
            f"✓ {self.TASK_DISPLAY_NAME} Result",
            f"  Message:   {self.message}",
            f"  Source:    {self.source_name}",
            f"  Estimate:  {self.estimate_name}",
        ]
        if self.error_name is not None:
            lines.append(f"  Error:     {self.error_name}")
        if diagnostics := self.diagnostics:
            lines.append(f"  Diagnostics: {', '.join(a.name for a in diagnostics.values())}")
        stats = self._statistics
        lines.append(f"  Samples:   {stats.valid_count}/{stats.evaluated_count} valid ({stats.invalid_count} invalid)")
        if stats.root_mean_squared_error is not None:
            lines.append(f"  RMSE:      {stats.root_mean_squared_error:.4f}")
        return "\n".join(lines)


# =============================================================================
# Task Runner
# =============================================================================


class CrossValidationRunner(
    TaskRunner[CrossValidationParameters, CrossValidationResultModel, CrossValidationResult],
    topic="geostatistics",
    task="cross-validation",
):
    """Runner for cross-validation compute tasks.

    Automatically registered — used by :func:`~evo.compute.tasks.run` for
    dispatch, or directly::

        result = await CrossValidationRunner(context, params, preview_flags=["geostatistics-preview"])
    """

    async def _get_result(self, raw_result: CrossValidationResultModel) -> CrossValidationResult:
        return CrossValidationResult(self._context, raw_result)
