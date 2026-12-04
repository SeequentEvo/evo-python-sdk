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

"""Independent kriging, IDW, KNN or multi-pass estimators combined into one target update.

Each domain estimator selects part of a shared target with its own filter and is evaluated
independently by the service. Domains may overlap: at each location the first finite estimate,
in estimator order, wins. The required ``estimated_by`` output records the name of the winning
estimator. All outputs are fully overwritten, so locations that no domain estimates are left
blank, even when updating existing attributes.

On block models the service groups the outputs: when ``estimated_by`` or any other output is newly
created, a new or ungrouped estimate is placed in a group named after it, and the new outputs go in
its ``Diagnostics`` subgroup. Existing attributes selected for update stay in their current groups.
"""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal

from evo.common import IContext
from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from ..common import AnyTargetAttribute, CreateAttribute, Filter, UpdateAttribute
from ..common.results import TaskAttribute
from ..common.runner import TaskRunner
from .kriging import KrigingDiagnostics, KrigingResult, KrigingResultModel, KrigingTargetResult
from .multi_pass_estimation import (
    INTEGER_ATTRIBUTE_TYPES,
    EstimationPass,
    IDWPassParameters,
    KNNPassParameters,
    KrigingPassParameters,
    output_spec,
    validate_output_attributes,
)

__all__ = [
    "CombinedParameters",
    "CombinedResult",
    "CombinedResultModel",
    "CombinedRunner",
    "CombinedTargetResult",
    "DomainEstimator",
    "MultiPassEstimator",
]

# Category targets accept categorical attributes on spatial objects, and string, boolean or
# integer columns on block models.
_CATEGORY_ATTRIBUTE_TYPES = frozenset({"category", "Utf8", "Boolean"}) | (INTEGER_ATTRIBUTE_TYPES - {"integer"})


class MultiPassEstimator(BaseModel):
    """Ordered fallback passes used as a single domain's estimator.

    Each pass estimates only the domain locations left unestimated by earlier passes.
    """

    model_config = {"extra": "forbid"}

    type: Literal["multi-pass"] = "multi-pass"
    passes: list[EstimationPass] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_pass_names(self) -> MultiPassEstimator:
        names = [estimation_pass.name for estimation_pass in self.passes]
        if len(names) != len(set(names)):
            raise ValueError("Pass names must be unique.")
        return self


DomainParameters = Annotated[
    KrigingPassParameters | IDWPassParameters | KNNPassParameters | MultiPassEstimator,
    Field(discriminator="type"),
]


class DomainEstimator(BaseModel):
    """A uniquely named domain with its own target filter and estimator.

    ``parameters`` accepts kriging, IDW or KNN settings, a :class:`MultiPassEstimator`, or a
    list of :class:`EstimationPass` as shorthand for a multi-pass estimator. Omit ``filter``
    to select every location within the shared target filter.
    """

    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1, pattern=r"\S")
    filter: Filter | None = None
    parameters: DomainParameters

    @field_validator("parameters", mode="before")
    @classmethod
    def _passes_shorthand(cls, value: Any) -> Any:
        if isinstance(value, list):
            return MultiPassEstimator(passes=value)
        return value


class CombinedParameters(BaseModel):
    """Estimate independent target domains in parallel and publish them together.

    ``target`` sets the object and the estimate attribute. ``estimated_by`` and the optional
    ``pass_index`` accept an attribute name, a typed target attribute, or an explicit
    create/update specification. ``pass_index`` records the winning pass of multi-pass
    estimators and -1 elsewhere. Diagnostics use ``KrigingDiagnostics``, are populated only
    where a kriging method won, and require at least one domain that uses kriging.

    Example::

        params = CombinedParameters(
            name="Ag estimation",
            target=block_model.attributes["Ag estimate"],
            estimated_by="estimated_by",
            pass_index="estimation_pass",
            estimators=[
                DomainEstimator(
                    name="LMS1",
                    filter=Filter(where=FilterCondition(attribute=gm, operator="in", values=["LMS1"])),
                    parameters=[
                        EstimationPass(name="Kriging", parameters=kriging),
                        EstimationPass(name="IDW fallback", parameters=idw),
                    ],
                ),
                DomainEstimator(
                    name="LMS2",
                    filter=Filter(where=FilterCondition(attribute=gm, operator="in", values=["LMS2"])),
                    parameters=kriging,
                ),
            ],
        )
        result = await run(manager, params, preview=True)
    """

    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1, pattern=r"\S")
    target: AnyTargetAttribute
    estimated_by: CreateAttribute | UpdateAttribute = Field(exclude=True)
    pass_index: CreateAttribute | UpdateAttribute | None = Field(None, exclude=True)
    estimators: list[DomainEstimator] = Field(min_length=1)
    """Domain estimators in priority order; the first finite estimate at a location wins."""
    target_filter: Filter | None = Field(None, exclude=True)
    """Shared domain for all estimators. Existing values outside it are cleared, not kept."""
    diagnostics: KrigingDiagnostics | None = Field(None, exclude=True)

    @model_validator(mode="wrap")
    @classmethod
    def _validate_outputs(cls, data: Any, handler: ValidatorFunctionWrapHandler) -> CombinedParameters:
        raw_target = data.get("target") if isinstance(data, dict) else None
        raw_estimated_by = data.get("estimated_by") if isinstance(data, dict) else None
        raw_index = data.get("pass_index") if isinstance(data, dict) else None
        if isinstance(data, dict):
            data = dict(data)
            if raw_estimated_by is not None:
                data["estimated_by"] = output_spec(raw_estimated_by)
            if raw_index is not None:
                data["pass_index"] = output_spec(raw_index)
        params = handler(data)

        names = [estimator.name for estimator in params.estimators]
        if len(names) != len(set(names)):
            raise ValueError("Domain names must be unique.")
        if params.diagnostics is not None and not any(_uses_kriging(e) for e in params.estimators):
            raise ValueError("Kriging diagnostics require at least one domain with a kriging method.")

        outputs = [
            ("estimate", params.target.attribute, raw_target),
            ("estimated_by", params.estimated_by, raw_estimated_by),
        ]
        if params.pass_index is not None:
            outputs.append(("pass_index", params.pass_index, raw_index))
        validate_output_attributes(
            params.target,
            outputs,
            params.diagnostics,
            {
                "estimated_by": (_CATEGORY_ATTRIBUTE_TYPES, "a category"),
                "pass_index": (INTEGER_ATTRIBUTE_TYPES, "an integer"),
            },
        )
        return params

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        result = handler(self)
        target = result["target"]
        target["estimated_by"] = self.estimated_by.model_dump(mode="json")
        if self.pass_index is not None:
            target["pass_index"] = self.pass_index.model_dump(mode="json")
        if self.target_filter is not None:
            target["filter"] = self.target_filter.model_dump(mode="json", exclude_none=True)
        if self.diagnostics is not None:
            target["diagnostics"] = self.diagnostics.model_dump(mode="json", exclude_none=True)
        return result


def _uses_kriging(estimator: DomainEstimator) -> bool:
    parameters = estimator.parameters
    methods = [p.parameters for p in parameters.passes] if isinstance(parameters, MultiPassEstimator) else [parameters]
    return any(isinstance(method, KrigingPassParameters) for method in methods)


class CombinedTargetResult(KrigingTargetResult):
    """Combined outputs; every attribute is ``None`` when all domains were empty and skipped."""

    attribute: TaskAttribute | None = None
    estimated_by: TaskAttribute | None = None
    pass_index: TaskAttribute | None = None


class CombinedResultModel(KrigingResultModel):
    """Raw service result for combined estimation."""

    target: CombinedTargetResult


class CombinedResult(KrigingResult):
    """Kriging-style result with access to the provenance and pass-index attributes."""

    TASK_DISPLAY_NAME: ClassVar[str] = "Combined Estimation"
    _target: CombinedTargetResult

    def __init__(self, context: IContext, model: CombinedResultModel) -> None:
        super().__init__(context, model)
        self._target = model.target

    @property
    def skipped(self) -> bool:
        """Whether every domain was empty, leaving the target unchanged."""
        return self._target.attribute is None

    @property
    def attribute_name(self) -> str | None:
        """The name of the estimate attribute, or ``None`` when every domain was skipped."""
        return None if self._target.attribute is None else self._target.attribute.name

    @property
    def estimated_by(self) -> TaskAttribute | None:
        """Category attribute naming the winning estimator, blank where unestimated."""
        return self._target.estimated_by

    @property
    def pass_index(self) -> TaskAttribute | None:
        """Winning multi-pass index, or -1 for other rows; ``None`` when not requested."""
        return self._target.pass_index

    def __str__(self) -> str:
        lines = [
            f"✓ {self.TASK_DISPLAY_NAME} Result",
            f"  Message:   {self.message}",
            f"  Target:    {self.target_name}",
        ]
        if self.skipped:
            return "\n".join(lines)
        lines.append(f"  Attribute: {self.attribute_name}")
        if self.estimated_by is not None:
            lines.append(f"  Estimated by: {self.estimated_by.name}")
        if self.pass_index is not None:
            lines.append(f"  Pass index: {self.pass_index.name}")
        if diagnostics := self.diagnostics:
            lines.append(f"  Diagnostics: {', '.join(a.name for a in diagnostics.values())}")
        return "\n".join(lines)


class CombinedRunner(
    TaskRunner[CombinedParameters, CombinedResultModel, CombinedResult],
    topic="geostatistics",
    task="combined-estimation",
):
    """Submit all domain estimators as a single compute job via ``run()`` or directly."""

    async def _get_result(self, raw_result: CombinedResultModel) -> CombinedResult:
        return CombinedResult(self._context, raw_result)
