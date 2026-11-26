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

"""Discovery-driven generic compute engine (async).

``ComputeClient`` is an instance-bound entry point to every compute task an
organization can run. It synthesises a topic/task namespace on the fly and, when
a task is run, reads that task's schema from the live discovery catalogue to shape
and submit the job::

    client = ComputeClient(context)
    result = await client.geostatistics.kriging.run(source=..., target=..., ...)

A call is checked, resolved, checked again and submitted: required parameters first
(before anything reaches the network), then ``evo.compute.resolution`` turns the
caller's objects and attributes into the references the schema declares, then optional
deep validation runs on that resolved payload -- the form the platform actually receives.
What comes back is hydrated against the task's ``results`` schema by
``evo.compute.outputs``, so the objects a task wrote can be loaded straight back.

Topic, task and parameter names are the platform's names with hyphens replaced by
underscores, so ``normal-score`` is reached as ``client.geostatistics.normal_score``.
``arun(topic, task, parameters)`` and ``asubmit(...)`` instead take the parameters exactly
as the task's schema names them, so a dictionary built from the published schema can be
passed as is. Both take the same path from there.

The catalogue is fetched the first time a task is run, or earlier by ``fetch_catalogue()``.
It is then held by the underlying ``DiscoveryClient``, so repeated runs are served
from there until its cache expires.

``run(...)`` submits and waits for hydrated results. ``submit(...)`` returns a
``TaskJob`` without waiting, exposing status and cancellation.
Both paths share the same discovery, parameter preparation and result hydration.

A task can opt into a hand-written surface through ``evo.compute.overrides``.
Named calls through ``arun`` and ``asubmit`` use the same override as attribute-based
calls, including its parameter checks and native result conversion.
"""

from __future__ import annotations

import inspect
import keyword
from collections.abc import Iterable
from typing import Any, Literal, Optional, Union
from uuid import UUID

from evo.common import APIConnector, IContext
from evo.common.interfaces import IFeedback

from .client import JobClient
from .discovery import DEFAULT_CACHE_TTL_SECONDS, DiscoveryClient
from .endpoints.models import TaskResource
from .exceptions import ParameterValidationError
from .jobs import TaskJob
from .outputs import TaskResult
from .overrides import load_override
from .resolution import ReferenceResolver
from .validation import validate_parameters

__all__ = [
    "ComputeClient",
]


_JSON_SCHEMA_TO_PYTHON: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "object": dict,
    "array": list,
}

# Shared by the runtime ``run`` docstring and the generated stub.
_RUN_FEEDBACK_NOTE = (
    "Progress feedback is not a ``run`` argument, so it never clashes with a task parameter.\n"
    "A notebook that has run ``%load_ext evo.widgets`` shows a progress bar while it waits.\n"
    "Change it with ``ComputeClient(context, fb=...)``, or call ``submit`` and pass it to ``job.results(fb=...)``."
)


def _normalise(name: str) -> str:
    """Map a platform name to a Python identifier (``normal-score`` -> ``normal_score``)."""
    return name.replace("-", "_")


def _python_annotation(prop: dict[str, Any]) -> Any:
    """Best-effort Python annotation for a JSON-Schema property."""
    if "enum" in prop:
        return Literal[tuple(prop["enum"])]  # type: ignore[misc]
    json_type = prop.get("type", "")
    if isinstance(json_type, list):
        members = [_JSON_SCHEMA_TO_PYTHON[t] for t in json_type if t != "null" and t in _JSON_SCHEMA_TO_PYTHON]
        base = members[0] if len(members) == 1 else (Union[tuple(members)] if members else Any)
        return Optional[base] if "null" in json_type else base
    return _JSON_SCHEMA_TO_PYTHON.get(json_type, Any)


def _map_python_names_to_schema_names(spec: TaskResource) -> dict[str, str]:
    """Map each parameter's Python name to the name the task's schema uses.

    A task's custom runner can rename parameters through ``PARAMETER_ALIASES``; other names
    are normalised. Empty when a parameter cannot have a keyword argument of its own: its
    Python name is not an identifier, is a reserved word, is ``preview`` (an argument of
    ``run`` itself), or collides with another parameter's.
    """
    override = load_override(_normalise(spec.topic), _normalise(spec.name))
    aliases = getattr(override, "PARAMETER_ALIASES", {}) if override is not None else {}
    schema_name_by_python_name: dict[str, str] = {}
    for schema_name in (spec.parameters or {}).get("properties", {}):
        python_name = aliases.get(schema_name, _normalise(schema_name))
        if (
            not python_name.isidentifier()
            or keyword.iskeyword(python_name)
            or python_name == "preview"
            or python_name in schema_name_by_python_name
        ):
            return {}
        schema_name_by_python_name[python_name] = schema_name
    return schema_name_by_python_name


def _signature_from_schema(spec: TaskResource, returns: type = TaskResult) -> inspect.Signature:
    """Synthesise a keyword-only ``run(...)`` signature from a task's parameter schema.

    Required parameters come first, then optional ones (defaulting to their schema
    default or ``None``), then the engine's own ``preview`` flag. Parameters that cannot
    all be named as keyword arguments are accepted as ``**parameters`` instead.

    :param returns: ``TaskResult`` for execution or ``TaskJob`` for submission.
    """
    schema = spec.parameters or {}
    properties: dict[str, Any] = schema.get("properties", {})
    required = list(schema.get("required", []))
    schema_name_by_python_name = _map_python_names_to_schema_names(spec)
    python_name_by_schema_name = {
        schema_name: python_name for python_name, schema_name in schema_name_by_python_name.items()
    }

    parameters: list[inspect.Parameter] = []
    if schema_name_by_python_name or not properties:
        for name in required:
            parameters.append(
                inspect.Parameter(
                    python_name_by_schema_name.get(name, name),
                    inspect.Parameter.KEYWORD_ONLY,
                    annotation=_python_annotation(properties.get(name, {})),
                )
            )
        for name, prop in properties.items():
            if name in required:
                continue
            parameters.append(
                inspect.Parameter(
                    python_name_by_schema_name[name],
                    inspect.Parameter.KEYWORD_ONLY,
                    default=prop.get("default", None),
                    annotation=_python_annotation(prop),
                )
            )
    # Preview tasks are an explicit opt-in, whether or not the task is behind a feature flag.
    parameters.append(inspect.Parameter("preview", inspect.Parameter.KEYWORD_ONLY, default=False, annotation=bool))
    if properties and not schema_name_by_python_name:
        parameters.append(inspect.Parameter("parameters", inspect.Parameter.VAR_KEYWORD, annotation=Any))
    return inspect.Signature(parameters, return_annotation=returns)


def _check_required_parameters_against_schema(
    spec: TaskResource, parameters: dict[str, Any], label: str, operation: str = "run"
) -> None:
    """Raise ``ParameterValidationError`` if a required schema parameter is missing.

    For parameters keyed by the schema's own names: ``arun``'s and ``asubmit``'s dictionary,
    and the ``**parameters`` fallback of ``run`` and ``submit``. ``signature.bind`` does the
    same for their keyword arguments. Names the schema doesn't declare follow its
    ``additionalProperties`` rule instead (see ``evo.compute.validation``).
    """
    for name in (spec.parameters or {}).get("required", []):
        if name not in parameters:
            detail = f"missing required parameter {name!r}"
            raise ParameterValidationError(f"{label}.{operation}(): {detail}", task=label, errors=[detail])


def _reject_engine_options(
    spec: TaskResource,
    parameters: dict[str, Any],
    label: str,
    operation: str = "run",
    *,
    keyed_by_schema_names: bool = False,
) -> None:
    """Raise ``ParameterValidationError`` if an engine option was passed as a task parameter.

    Names the schema doesn't declare are otherwise forwarded to the task, so a misplaced
    ``validate=False`` would be sent as task input instead of turning validation off, and a
    ``preview`` key in ``arun``'s dictionary instead of opting in to preview.

    :param keyed_by_schema_names: ``parameters`` came from ``arun``'s or ``asubmit``'s
        dictionary rather than keyword arguments, which only changes how the error describes them.
    """
    properties = (spec.parameters or {}).get("properties", {}) or {}
    misplaced = [name for name in parameters if name in (*_ENGINE_OPTIONS, "preview") and name not in properties]
    if misplaced:
        names = ", ".join(repr(name) for name in misplaced)
        if keyed_by_schema_names:
            unexpected = f"unexpected {'parameter' if len(misplaced) == 1 else 'parameters'} {names}"
        else:
            unexpected = f"got an unexpected keyword {'argument' if len(misplaced) == 1 else 'arguments'} {names}"
        detail = f"{unexpected}{_engine_option_hint(misplaced, operation)}"
        raise ParameterValidationError(f"{label}.{operation}(): {detail}", task=label, errors=[detail])


# Options of ``ComputeClient`` (and, apart from ``fb``, of ``arun`` and ``asubmit``). A task's
# ``run`` and ``submit`` take only task parameters, so these would otherwise be read as
# (unknown) task parameters.
_ENGINE_OPTIONS = ("validate", "deep_validation", "check_schemas", "fb")


def _engine_option_hint(unexpected: Iterable[str], operation: str = "run") -> str:
    """Explain where each engine option goes when it was passed to a task's method, else ``""``."""
    by_name = "client.asubmit(...)" if operation == "submit" else "client.arun(...)"
    hint = "".join(
        f". {name} is an engine option, not a task parameter: set it on ComputeClient(...) "
        f"or pass it to {'job.results(...)' if name == 'fb' else by_name}"
        for name in _ENGINE_OPTIONS
        if name in unexpected
    )
    if "preview" in unexpected:
        # Only reachable through a dictionary of parameters: ``run`` and ``submit`` take ``preview`` themselves.
        hint += f". preview is not a task parameter: pass it to {by_name}"
    return hint


def _task_label(spec: TaskResource) -> str:
    """The task as Python spells it, such as ``geostatistics.normal_score``, for error messages."""
    return f"{_normalise(spec.topic)}.{_normalise(spec.name)}"


class ComputeClient:
    """Instance-bound async entry point to the compute task catalogue.

    Reach any discoverable task as ``client.<topic>.<task>`` (with hyphens replaced by
    underscores, such as ``client.geostatistics.normal_score``) and call
    ``await client.<topic>.<task>.run(...)`` to submit it and wait for its results.
    ``arun`` does the same for topic and task names held as strings, with the parameters
    in a dictionary keyed by the names in the task's schema. ``fetch_catalogue`` lists the
    available tasks and their parameter and result schemas. Calling it first also lets
    ``dir(client)`` and ``help(client.<topic>.<task>.run)`` describe the tasks before any of
    them has run.

    :param context: An authenticated Evo context.
    :param cache_ttl_seconds: How long a discovered task catalogue is cached.
    :param validate: Check the parameters against the task's JSON Schema before submitting
        (required-field presence, and, under ``deep_validation``, known value constraints).
        Defaults to ``True``. ``False`` turns off deep validation too, whatever
        ``deep_validation`` says. It does *not* make the call unchecked: required parameters
        are still checked, and explicit extra-field rules still apply. Custom runners also
        retain their own parameter checks.
    :param deep_validation: Additionally check the full JSON Schema Draft 2020-12 constraints.
        Defaults to ``False``. Only consulted when ``validate`` is ``True``.
    :param check_schemas: Check that each referenced geoscience object is of a schema the
        task declares support for. Defaults to following ``validate``. Independent of it
        because the cost and the question differ: schema validation is local and free,
        while this loads each referenced object's metadata. Pass ``False`` to keep
        validation but skip the requests, or ``True`` alongside ``validate=False`` to keep
        the guard that catches an object the task cannot read.
    :param fb: Feedback used while waiting for any job submitted by this client.
        Set it here so engine options do not occupy task parameter names in the namespace.
        ``TaskJob.results`` can override it for one wait. By default, each wait uses the same
        feedback as ``tasks.run``: a progress bar labelled with the task in a notebook that
        has run ``%load_ext evo.widgets``, and nothing elsewhere. Pass ``NoFeedback`` to
        turn it off.

    ``validate``, ``deep_validation``, ``check_schemas`` and ``fb`` are engine options, so they
    are set here (or, for the validation options, passed to ``arun`` or ``asubmit``). A task's
    ``run(...)`` and ``submit(...)`` take only the task's own parameters.
    """

    def __init__(
        self,
        context: IContext,
        *,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        validate: bool = True,
        deep_validation: bool = False,
        check_schemas: bool | None = None,
        fb: IFeedback | None = None,
    ) -> None:
        self._context = context
        self._org_id: UUID = context.get_org_id()
        self._connector: APIConnector = context.get_connector()
        self._discovery = DiscoveryClient.from_context(context, cache_ttl_seconds=cache_ttl_seconds)
        self._resolver = ReferenceResolver(context)
        self._validate = validate
        self._deep_validation = deep_validation
        self._check_schemas = check_schemas
        self._fb = fb

    @property
    def context(self) -> IContext:
        """The context used to submit tasks and load their results."""
        return self._context

    # -- dynamic namespace ------------------------------------------------- #

    def __getattr__(self, name: str) -> _TopicProxy:
        # Only fires for names not found normally. Private/dunder probes must raise.
        if name.startswith("_"):
            raise AttributeError(name)
        return _TopicProxy(self, name)

    def __dir__(self) -> list[str]:
        return sorted(
            set(super().__dir__()) | {_normalise(resource.topic) for resource in self._discovery.peek_tasks()}
        )

    def __repr__(self) -> str:
        return f"ComputeClient(org_id={str(self._org_id)!r})"

    # -- non-blocking reads of the discovery cache -------------------------- #

    def _peek_spec(self, topic: str, task: str) -> TaskResource | None:
        """Return an already-discovered spec, or ``None`` while the catalogue is unfetched or stale."""
        for resource in self._discovery.peek_tasks():
            if _normalise(resource.topic) == _normalise(topic) and _normalise(resource.name) == _normalise(task):
                return resource
        return None

    # -- catalogue --------------------------------------------------------- #

    async def fetch_catalogue(self, *, force_refresh: bool = False) -> list[TaskResource]:
        """List the compute tasks this organization can run, with their parameter and result schemas.

        Optional: call it before running a task to fill the discovery cache, so that
        ``dir(client)``, ``dir(client.<topic>)`` and ``help(client.<topic>.<task>.run)``
        describe the catalogue straight away. Tasks fetch the catalogue themselves when
        they run, so this call is never required before running one.

        Reuses the catalogue while its cache is valid. When a fetch is needed,
        authentication, access and network errors are raised to the caller.

        :param force_refresh: Fetch the latest catalogue from the service even if it is cached.

        :return: The available tasks, with their descriptions and schemas.
        """
        return await self._discovery.list_tasks(force_refresh=force_refresh)

    # -- execution --------------------------------------------------------- #

    async def arun(
        self,
        topic: str,
        task: str,
        parameters: dict[str, Any],
        *,
        preview: bool = False,
        validate: bool | None = None,
        deep_validation: bool | None = None,
        check_schemas: bool | None = None,
    ) -> Any:
        """Run a task by name and wait for its results, using its custom runner when one is registered.

        ``parameters`` holds the task's parameters exactly as its schema names them, such as
        ``{"target-face-count": 1000}``, so a dictionary built from the published schema can
        be passed as is. Topic and task names may be spelled as the platform publishes them
        or with underscores. Custom tasks return their native result; other tasks return
        ``TaskResult``. Feedback comes from the client; for one call, use ``asubmit`` and pass
        ``fb`` to ``job.results``.

        :param topic: The task topic.
        :param task: The task name.
        :param parameters: The task parameters, keyed by the names in the task's schema.
        :param preview: Opt in to running a preview task. Defaults to ``False``.
        :param validate: Override the client's schema-validation setting for this call.
            ``False`` skips the schema checks, but not the check for required parameters or
            the schema's explicit extra-field rules.
        :param deep_validation: Override the client's deep-validation setting for this call.
            Only consulted when validation is enabled.
        :param check_schemas: Override the client's supported-schema setting for this call.
            Falls back to ``validate`` when neither is set.

        :return: The results of the finished job.

        :raises AttributeError: If the topic does not advertise the task.
        :raises ParameterValidationError: If the parameters or referenced objects fail validation.
        :raises TaskSchemaError: If the task's published schema is itself invalid, so the
            parameters could not be checked against it.
        """
        options = dict(preview=preview, validate=validate, deep_validation=deep_validation, check_schemas=check_schemas)
        if (override := load_override(_normalise(topic), _normalise(task))) is not None:
            return await override.bind(self, topic, task).run_parameters(parameters, **options)
        job = await self._submit_schema_parameters(topic, task, parameters, "run", **options)
        return await job.results()

    async def asubmit(
        self,
        topic: str,
        task: str,
        parameters: dict[str, Any],
        *,
        preview: bool = False,
        validate: bool | None = None,
        deep_validation: bool | None = None,
        check_schemas: bool | None = None,
    ) -> TaskJob[Any]:
        """Submit by name, using the same custom runner as attribute-based submission.

        ``parameters``, ``preview`` and the validation options have the same meaning as on
        ``arun``. The accepted job carries its result converter and client feedback for the
        caller's eventual wait.
        """
        options = dict(preview=preview, validate=validate, deep_validation=deep_validation, check_schemas=check_schemas)
        if (override := load_override(_normalise(topic), _normalise(task))) is not None:
            return await override.bind(self, topic, task).submit_parameters(parameters, **options)
        return await self._submit_schema_parameters(topic, task, parameters, "submit", **options)

    async def _submit_schema_parameters(
        self,
        topic: str,
        task: str,
        parameters: dict[str, Any],
        operation: str,
        *,
        preview: bool,
        validate: bool | None,
        deep_validation: bool | None,
        check_schemas: bool | None,
    ) -> TaskJob[TaskResult]:
        """Submit parameters keyed by the schema's names, as ``arun`` and ``asubmit`` take them."""
        spec = await self._resolve_spec(topic, task)
        label = _task_label(spec)
        _check_required_parameters_against_schema(spec, parameters, label, operation)
        _reject_engine_options(spec, parameters, label, operation, keyed_by_schema_names=True)
        return await self._prepare_and_submit(
            spec,
            dict(parameters),
            operation,
            preview=preview,
            validate=validate,
            deep_validation=deep_validation,
            check_schemas=check_schemas,
        )

    async def _run_with_python_names(
        self,
        topic: str,
        task: str,
        arguments: dict[str, Any],
        *,
        validate: bool | None = None,
        deep_validation: bool | None = None,
        check_schemas: bool | None = None,
    ) -> TaskResult:
        """Run a task with ``client.<topic>.<task>.run(...)``'s keyword arguments and wait for its results."""
        job = await self._submit_with_python_names(
            topic,
            task,
            arguments,
            "run",
            validate=validate,
            deep_validation=deep_validation,
            check_schemas=check_schemas,
        )
        return await job.results()

    async def _submit_with_python_names(
        self,
        topic: str,
        task: str,
        arguments: dict[str, Any],
        operation: str,
        *,
        validate: bool | None = None,
        deep_validation: bool | None = None,
        check_schemas: bool | None = None,
    ) -> TaskJob[TaskResult]:
        """Submit a task with ``run(...)``'s or ``submit(...)``'s keyword arguments.

        The arguments are bound to the task's synthesised signature, then renamed to the
        names the task's schema uses before they take the same path as ``arun``. Names the
        signature doesn't have are forwarded as given, for the schema's extra-field rule to
        judge. A custom runner sends its prepared arguments through here too. Every error
        names the operation the caller used.
        """
        spec = await self._resolve_spec(topic, task)
        label = _task_label(spec)
        signature = _signature_from_schema(spec)
        accepts_extra = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()
        )
        extra_parameters = (
            {}
            if accepts_extra
            else {name: value for name, value in arguments.items() if name not in signature.parameters}
        )
        try:
            bound = signature.bind(**{name: value for name, value in arguments.items() if name not in extra_parameters})
        except TypeError as error:
            # ``bind`` doesn't say which task was called, so name it as Python does for a
            # regular function. The original error adds nothing beyond its message, which
            # is kept, so its traceback is not chained.
            detail = f"{error}{_engine_option_hint(set(arguments) - set(signature.parameters), operation)}"
            raise ParameterValidationError(f"{label}.{operation}(): {detail}", task=label, errors=[detail]) from None

        # Forward only what the caller actually passed, so unset optionals fall back to the
        # platform's own defaults while an explicit ``None`` is still sent.
        bound_parameters = dict(bound.arguments)
        preview = bool(bound_parameters.pop("preview", signature.parameters["preview"].default))
        schema_name_by_python_name = _map_python_names_to_schema_names(spec)
        if schema_name_by_python_name:
            schema_parameters = {
                schema_name_by_python_name.get(python_name, python_name): value
                for python_name, value in bound_parameters.items()
            }
        else:
            # ``**parameters`` fallback: ``run`` only takes ``preview`` and ``**parameters``,
            # and the caller already used the schema's names.
            schema_parameters = dict(bound_parameters.pop("parameters", {}))
            _check_required_parameters_against_schema(spec, schema_parameters, label, operation)
        schema_parameters.update(extra_parameters)
        _reject_engine_options(spec, schema_parameters, label, operation)
        return await self._prepare_and_submit(
            spec,
            schema_parameters,
            operation,
            preview=preview,
            validate=validate,
            deep_validation=deep_validation,
            check_schemas=check_schemas,
        )

    async def _prepare_and_submit(
        self,
        spec: TaskResource,
        parameters: dict[str, Any],
        operation: str,
        *,
        preview: bool,
        validate: bool | None,
        deep_validation: bool | None,
        check_schemas: bool | None,
    ) -> TaskJob[TaskResult]:
        """Validate and resolve parameters keyed by the schema's names, then submit them."""
        label = _task_label(spec)
        if validate is None:
            validate = self._validate
        if deep_validation is None:
            deep_validation = self._deep_validation
        if check_schemas is None:
            check_schemas = self._check_schemas if self._check_schemas is not None else validate
        # ``validate`` masters the schema checks; ``check_schemas`` stands on its own.
        if validate:
            # Required fields first: a missing parameter is worth reporting before resolution
            # spends a request loading the objects the other parameters name.
            validate_parameters(spec, parameters, task_label=label, operation=operation)
        parameters = await self._resolver.resolve(
            spec, parameters, check_schemas=check_schemas, task_label=label, operation=operation
        )
        if validate and deep_validation:
            validate_parameters(spec, parameters, deep=True, task_label=label, operation=operation)

        job: JobClient[dict] = await JobClient.submit(
            connector=self._connector,
            org_id=self._org_id,
            topic=spec.topic,
            task=spec.name,
            parameters=parameters,
            result_type=dict,
            preview=preview,
        )
        return self._hydrate_job(job, spec)

    def _hydrate_job(self, job: JobClient[dict], spec: TaskResource) -> TaskJob[TaskResult]:
        async def hydrate(payload: dict[str, Any]) -> TaskResult:
            return TaskResult(payload, spec.results, self._context)

        return TaskJob(job, hydrate, self._fb)

    async def _restore_job(self, url: str, *, preview: bool) -> TaskJob[Any]:
        backend = JobClient.from_url(self._connector, url, result_type=dict, preview=preview)
        if backend.org_id != self._org_id:
            raise ValueError("The job URL does not match the context organization.")
        spec = await self._resolve_spec(backend.topic, backend.task)
        job = self._hydrate_job(backend, spec)
        if (override := load_override(_normalise(spec.topic), _normalise(spec.name))) is not None:
            return job.map(override.bind(self, spec.topic, spec.name).convert_result)
        return job

    async def _resolve_spec(self, topic: str, task: str) -> TaskResource:
        """Return the discovery spec for ``topic``/``task``, whether spelled with hyphens or underscores.

        The catalogue lives in ``DiscoveryClient``, which fetches
        it once and serves it from there until its TTL expires.
        """
        topic_tasks = [
            resource
            for resource in await self._discovery.list_tasks()
            if _normalise(resource.topic) == _normalise(topic)
        ]
        for resource in topic_tasks:
            if _normalise(resource.name) == _normalise(task):
                return resource

        available = ", ".join(sorted(_normalise(resource.name) for resource in topic_tasks)) or "(none)"
        raise AttributeError(f"no task {task!r} in topic {topic!r}. Available: {available}")


class _TopicProxy:
    """A single topic within the catalogue; resolves attribute access to task proxies."""

    def __init__(self, client: ComputeClient, topic: str) -> None:
        self._client = client
        self._topic = topic

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if (override := load_override(_normalise(self._topic), _normalise(name))) is not None:
            return override.bind(self._client, self._topic, name)
        return _TaskProxy(self._client, self._topic, name)

    def __dir__(self) -> list[str]:
        return sorted(
            set(super().__dir__())
            | {
                _normalise(resource.name)
                for resource in self._client._discovery.peek_tasks()
                if _normalise(resource.topic) == _normalise(self._topic)
            }
        )

    def __repr__(self) -> str:
        return f"<compute topic {self._topic!r}>"


class _TaskProxy:
    """A single task; exposes schema-shaped async ``run(...)`` and ``submit(...)``."""

    def __init__(self, client: ComputeClient, topic: str, task: str) -> None:
        self._client = client
        self._topic = topic
        self._task = task
        self.run = _make_run(client, topic, task)
        self.submit = _make_submit(client, topic, task)

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | {"run", "submit"})

    def __repr__(self) -> str:
        return f"<compute task {self._topic!r}.{_normalise(self._task)!r}>"


def _make_run(client: ComputeClient, topic: str, task: str):
    """Build the async ``run`` callable for a task proxy.

    If the task's schema has already been discovered, the callable advertises a synthesised
    signature for editor tab-completion. Otherwise it accepts generic keyword arguments and the
    schema is fetched on first call, after which the callable re-describes itself. Either way
    discovery is never triggered by attribute access alone.
    """

    async def run(**parameters: Any) -> TaskResult:
        try:
            return await client._run_with_python_names(topic, task, parameters)
        finally:
            # The first call populates the catalogue, so this callable can now describe itself.
            # Safe to repeat: it recomputes the same shape, or picks up a newer spec after a refresh.
            _describe_from_schema(run, client, topic, task, note=_RUN_FEEDBACK_NOTE)

    run.__name__ = "run"
    run.__qualname__ = f"{_normalise(task)}.run"
    run.__doc__ = _RUN_FEEDBACK_NOTE
    _describe_from_schema(run, client, topic, task, note=_RUN_FEEDBACK_NOTE)
    return run


def _make_submit(client: ComputeClient, topic: str, task: str):
    """Build the async submit callable without discovery on attribute access."""

    async def submit(**parameters: Any) -> TaskJob[TaskResult]:
        try:
            return await client._submit_with_python_names(topic, task, parameters, "submit")
        finally:
            _describe_from_schema(submit, client, topic, task, TaskJob)

    submit.__name__ = "submit"
    submit.__qualname__ = f"{_normalise(task)}.submit"
    _describe_from_schema(submit, client, topic, task, TaskJob)
    return submit


def _describe_from_schema(
    run: Any, client: ComputeClient, topic: str, task: str, returns: type = TaskResult, note: str = ""
) -> None:
    """Shape ``run``'s signature and docstring from the task schema, if it has been discovered."""
    if (spec := client._peek_spec(topic, task)) is not None:
        run.__signature__ = _signature_from_schema(spec, returns)
        run.__doc__ = "\n\n".join(part for part in ((spec.description or "").strip(), note) if part) or run.__doc__
