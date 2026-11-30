"""Sequential kriging, IDW and KNN estimation on a shared target.

Each pass estimates only locations left unestimated by earlier passes. The
required ``pass_index`` output records the one-based successful pass, or -1
where no pass succeeded. All outputs are written together by the service.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from evo.common import IContext
from evo.objects.typed import Attribute, BlockModelAttribute
from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    ValidatorFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from ..common import (
    AnySourceAttribute,
    AnyTargetAttribute,
    CreateAttribute,
    Filter,
    GeoscienceObjectReference,
    SearchNeighborhood,
    Target,
    UpdateAttribute,
    attribute_spec,
)
from ..common.discretization import BlockDiscretization
from ..common.results import TaskAttribute
from ..common.runner import TaskRunner
from ..common.source_target import AnyTypedAttribute
from .kriging import (
    KrigingDiagnostics,
    KrigingResult,
    KrigingResultModel,
    KrigingTargetResult,
    OrdinaryKriging,
    SimpleKriging,
)

__all__ = [
    "INTEGER_ATTRIBUTE_TYPES",
    "EstimationPass",
    "IDWPassParameters",
    "KNNPassParameters",
    "KrigingPassParameters",
    "MultiPassParameters",
    "MultiPassResult",
    "MultiPassResultModel",
    "MultiPassRunner",
    "MultiPassTargetResult",
    "output_spec",
    "validate_output_attributes",
]


INTEGER_ATTRIBUTE_TYPES = frozenset(
    {"integer", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"}
)


def output_spec(raw: Any) -> Any:
    """Expand an attribute name shorthand, or a typed attribute, into a create/update specification."""
    return CreateAttribute(name=raw) if isinstance(raw, str) else attribute_spec(raw)


def validate_output_attributes(
    target: Target,
    outputs: list[tuple[str, CreateAttribute | UpdateAttribute, Any]],
    diagnostics: KrigingDiagnostics | None,
    attribute_types: dict[str, tuple[frozenset[str], str]],
) -> None:
    """Check that every output belongs to the target object and writes to its own attribute.

    ``outputs`` holds ``(label, spec, raw_value)`` triples, including the estimate; requested
    diagnostics are appended. ``attribute_types`` maps a label to the existing attribute types it
    may update and a description used in the error message.
    """
    target_object = target.object.split("?", 1)[0]
    outputs = list(outputs)
    if diagnostics is not None:
        for field in KrigingDiagnostics.model_fields:
            if (spec := getattr(diagnostics, field)) is not None:
                source = diagnostics._source_objects.get(field)
                if source is not None and source.split("?", 1)[0] != target_object:
                    raise ValueError(f"Diagnostic {field!r} belongs to a different object than the target.")
                outputs.append((field, spec, None))

    claimed_names: set[str] = set()
    claimed_references: set[str] = set()
    for label, spec, raw in outputs:
        if isinstance(raw, AnyTypedAttribute):
            if raw._obj is None or str(raw._obj.metadata.url).split("?", 1)[0] != target_object:
                raise ValueError(f"Output {label!r} belongs to a different object than the target.")
            if (
                label in attribute_types
                and isinstance(raw, (Attribute, BlockModelAttribute))
                and raw.attribute_type not in attribute_types[label][0]
            ):
                raise ValueError(f"{label} must be {attribute_types[label][1]} attribute.")
        name = spec.name if isinstance(spec, CreateAttribute) else None
        if isinstance(raw, AnyTypedAttribute):
            name = raw.name
        elif diagnostics is not None and label in KrigingDiagnostics.model_fields:
            name = name or diagnostics._attribute_names.get(label)
        if name is not None:
            if name in claimed_names:
                raise ValueError(f"Every output must use a different attribute; duplicate: {name!r}.")
            claimed_names.add(name)
        if isinstance(spec, UpdateAttribute):
            if spec.reference in claimed_references:
                raise ValueError(f"Every output must use a different attribute; duplicate: {spec.reference!r}.")
            claimed_references.add(spec.reference)


class _EstimationPassParameters(BaseModel):
    """Source and search inputs shared by all estimation methods."""

    model_config = {"populate_by_name": True, "extra": "forbid"}

    source: AnySourceAttribute
    search: SearchNeighborhood = Field(alias="neighborhood")
    source_filter: Filter | None = Field(None, exclude=True)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        result = handler(self)
        if self.source_filter is not None:
            result["source"]["filter"] = self.source_filter.model_dump(mode="json", exclude_none=True)
        return result


class KNNPassParameters(_EstimationPassParameters):
    """Arithmetic-mean nearest-neighbour settings, without a separate target."""

    type: Literal["knn"] = "knn"


class IDWPassParameters(_EstimationPassParameters):
    """Inverse-distance weighting settings for one fallback pass."""

    type: Literal["idw"] = "idw"
    power: float = Field(gt=0, allow_inf_nan=False)


class KrigingPassParameters(_EstimationPassParameters):
    """Kriging settings using the same high-level inputs as ``KrigingParameters``."""

    type: Literal["kriging"] = "kriging"
    variogram: GeoscienceObjectReference
    method: SimpleKriging | OrdinaryKriging = Field(default_factory=OrdinaryKriging, alias="kriging_method")
    block_discretisation: BlockDiscretization | None = Field(None, alias="block_discretization")


class EstimationPass(BaseModel):
    """A uniquely named pass; list order determines fallback priority."""

    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1, pattern=r"\S")
    parameters: KrigingPassParameters | IDWPassParameters | KNNPassParameters = Field(discriminator="type")


class MultiPassParameters(BaseModel):
    """Estimate onto one target using ordered fallback passes.

    ``source`` and ``target`` accept typed object attributes, just like kriging.
    ``pass_index`` accepts an attribute name, a typed target attribute, or an
    explicit create/update specification. Diagnostics use ``KrigingDiagnostics``
    and are populated only at locations estimated by a kriging pass.

    Example::

        params = MultiPassParameters(
            name="Grade estimation",
            target=block_model.attributes["estimated_grade"],
            pass_index=block_model.attributes["estimation_pass"],
            passes=[
                EstimationPass(
                    name="Kriging",
                    parameters=KrigingPassParameters(
                        source=pointset.attributes["grade"],
                        variogram=variogram,
                        search=search,
                    ),
                ),
                EstimationPass(
                    name="IDW fallback",
                    parameters=IDWPassParameters(
                        source=pointset.attributes["grade"], search=wider_search, power=2,
                    ),
                ),
            ],
        )
        result = await run(manager, params, preview=True)
    """

    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1, pattern=r"\S")
    target: AnyTargetAttribute
    pass_index: CreateAttribute | UpdateAttribute = Field(exclude=True)
    passes: list[EstimationPass] = Field(min_length=1)
    target_filter: Filter | None = Field(None, exclude=True)
    diagnostics: KrigingDiagnostics | None = Field(None, exclude=True)
    update_mode: Literal["auto", "merge", "replace"] = Field("auto", exclude=True)
    """Auto merges filtered domains and replaces otherwise; merge preserves unevaluated rows."""

    @model_validator(mode="wrap")
    @classmethod
    def _validate_outputs(cls, data: Any, handler: ValidatorFunctionWrapHandler) -> MultiPassParameters:
        raw_target = data.get("target") if isinstance(data, dict) else None
        raw_index = data.get("pass_index") if isinstance(data, dict) else None
        if isinstance(data, dict):
            data = dict(data)
            data["pass_index"] = output_spec(raw_index)
        params = handler(data)
        names = [estimation_pass.name for estimation_pass in params.passes]
        if len(names) != len(set(names)):
            raise ValueError("Pass names must be unique.")

        validate_output_attributes(
            params.target,
            [("estimate", params.target.attribute, raw_target), ("pass_index", params.pass_index, raw_index)],
            params.diagnostics,
            {"pass_index": (INTEGER_ATTRIBUTE_TYPES, "an integer")},
        )
        return params

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        result = handler(self)
        result["target"]["pass_index"] = self.pass_index.model_dump(mode="json")
        result["target"]["update_mode"] = self.update_mode
        if self.target_filter is not None:
            result["target"]["filter"] = self.target_filter.model_dump(mode="json", exclude_none=True)
        if self.diagnostics is not None:
            result["target"]["diagnostics"] = self.diagnostics.model_dump(mode="json", exclude_none=True)
        return result


class MultiPassTargetResult(KrigingTargetResult):
    """Shared estimate, provenance, and optional diagnostic outputs."""

    pass_index: TaskAttribute


class MultiPassResultModel(KrigingResultModel):
    """Raw service result for multi-pass estimation."""

    target: MultiPassTargetResult


class MultiPassResult(KrigingResult):
    """Kriging-style result with access to the successful-pass index attribute."""

    TASK_DISPLAY_NAME: ClassVar[str] = "Multi-Pass Estimation"
    _target: MultiPassTargetResult

    def __init__(self, context: IContext, model: MultiPassResultModel) -> None:
        super().__init__(context, model)
        self._target = model.target

    @property
    def pass_index(self) -> TaskAttribute:
        """Attribute containing one-based pass indices, or -1 for unestimated rows."""
        return self._target.pass_index


class MultiPassRunner(
    TaskRunner[MultiPassParameters, MultiPassResultModel, MultiPassResult],
    topic="geostatistics-ca1ac030",
    task="multi-pass-estimation",
):
    """Submit all passes as a single compute job via ``run()`` or directly."""

    async def _get_result(self, raw_result: MultiPassResultModel) -> MultiPassResult:
        return MultiPassResult(self._context, raw_result)
