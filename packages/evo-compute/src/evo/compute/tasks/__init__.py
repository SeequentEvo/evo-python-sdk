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

"""Task-specific clients for Evo Compute.

This module provides a unified interface for running compute tasks. Tasks are
dispatched based on their parameter types using a registry system.

Example::

    >>> from evo.compute.tasks import run, SearchNeighborhood, Target
    >>> from evo.compute.tasks.geostatistics.break_ties import BreakTiesParameters
    >>> from evo.compute.tasks.geostatistics.kriging import KrigingParameters
    >>>
    >>> # Run a single task
    >>> result = await run(manager, KrigingParameters(...))
    >>>
    >>> # Tasks that are still in preview need their API preview flag
    >>> result = await run(manager, BreakTiesParameters(...), preview_flags=["geostatistics-preview"])
    >>>
    >>> # Run multiple tasks (same or different types)
    >>> results = await run(manager, [
    ...     KrigingParameters(...),
    ...     KrigingParameters(...),
    ... ])
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import overload

from evo.common import IContext
from evo.common.interfaces import IFeedback
from evo.common.utils import create_default_feedback

# Import task modules to trigger registration
from . import geostatistics as _geostatistics_module  # noqa: F401

# Shared components from common module
from .common import (
    AllOfFilter,
    AnyOfFilter,
    BlockDiscretization,
    CreateAttribute,
    Ellipsoid,
    EllipsoidRanges,
    Filter,
    FilterCondition,
    Rotation,
    Source,
    Target,
    UpdateAttribute,
    run_tasks,
)

# Result list wrapper for pretty-printing
from .common.results import TaskResultList

# Result types from common (generic base classes)
from .common.runner import TParams, TResult

# Geostatistics search neighborhood types
from .geostatistics import SearchNeighborhood, SimpleSearchNeighborhood

# Break Ties-specific result types
from .geostatistics.break_ties import BreakTiesResult

# Cross-Validation result types
from .geostatistics.cross_validation import CrossValidationResult

# Declustering result types
from .geostatistics.declustering import DeclusteringResult

# Kriging-specific result types
from .geostatistics.kriging import (
    KrigingDiagnostics,
    KrigingResult,
)

# Location-Wise result types
from .geostatistics.location_wise import LocationWiseResult


@overload
async def run(
    context: IContext,
    parameters: TParams,
    *,
    preview_flags: Sequence[str] = ...,
    preview: bool = ...,
    fb: IFeedback | None = ...,
) -> TResult: ...


@overload
async def run(
    context: IContext,
    parameters: list[TParams],
    *,
    preview_flags: Sequence[str] = ...,
    preview: bool = ...,
    fb: IFeedback | None = ...,
) -> TaskResultList[TResult]: ...


async def run(
    context: IContext,
    parameters: TParams | list[TParams],
    *,
    preview_flags: Sequence[str] = (),
    preview: bool = False,
    fb: IFeedback | None = None,
) -> TResult | TaskResultList[TResult]:
    """
    Run one or more compute tasks.

    Tasks are dispatched to the appropriate runner based on the parameter type.
    This allows running different task types together in a single call.

    Args:
        context: The context providing connector and org_id
        parameters: A single parameter object or list of parameters (can be mixed types)
        preview_flags: Named API preview features to enable for every task, such as
            ``"geostatistics-preview"`` for tasks that are still in preview.
        preview: Deprecated; use ``preview_flags`` instead. Set to True to send the legacy
            ``API-Preview: opt-in`` header, which enables every preview feature and emits a
            :class:`DeprecationWarning`. Defaults to False.
        fb: Feedback interface for progress updates. If not provided, a default
            feedback is created via the registered feedback factory (see
            :func:`~evo.common.utils.set_feedback_factory`). Pass
            :data:`~evo.common.utils.NoFeedback` to explicitly suppress feedback.

    Returns:
        TaskResult for a single task, or TaskResults for multiple tasks

    Raises:
        ValueError: If two of the tasks would write to the same output. This is checked
            before any task is submitted.

    Example (single task)::

        >>> from evo.compute.tasks import run, SearchNeighborhood, Target
        >>> from evo.compute.tasks.geostatistics.kriging import KrigingParameters
        >>>
        >>> params = KrigingParameters(
        ...     source=pointset.attributes["grade"],
        ...     target=Target.new_attribute(block_model, "kriged_grade"),
        ...     variogram=variogram,
        ...     neighborhood=SearchNeighborhood(
        ...         ellipsoid=var_ell.scaled(2.0),
        ...         max_samples=20,
        ...     ),
        ... )
        >>> result = await run(manager, params)

    Example (multiple tasks)::

        >>> results = await run(manager, [
        ...     KrigingParameters(...),
        ...     KrigingParameters(...),
        ... ])
        >>> results[0]  # Access first result
    """

    # Convert single parameter to list for uniform handling
    is_single = not isinstance(parameters, list)
    param_list = [parameters] if is_single else parameters

    if len(param_list) == 0:
        return TaskResultList([])

    # Create default feedback if none provided
    actual_fb = fb if fb is not None else create_default_feedback("Tasks")

    # Delegate to the common run_tasks implementation
    results = await run_tasks(context, param_list, fb=actual_fb, preview_flags=preview_flags, preview=preview)

    # Return single result or wrapped results
    if is_single:
        return results[0]
    return TaskResultList(results)


__all__ = [
    "AllOfFilter",
    "AnyOfFilter",
    "BlockDiscretization",
    "BreakTiesResult",
    "CreateAttribute",
    "CrossValidationResult",
    "DeclusteringResult",
    "Ellipsoid",
    "EllipsoidRanges",
    "Filter",
    "FilterCondition",
    "KrigingDiagnostics",
    "KrigingResult",
    "LocationWiseResult",
    "Rotation",
    "SearchNeighborhood",
    "SimpleSearchNeighborhood",
    "Source",
    "Target",
    "TaskResultList",
    "UpdateAttribute",
    "run",
]
