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

Topic, task and parameter names are the platform's names with hyphens replaced by
underscores, so ``normal-score`` is reached as ``client.geostatistics.normal_score``.
``arun(topic, task, parameters)`` instead takes the parameters exactly as the task's
schema names them, so a dictionary built from the published schema can be passed as is.
Both are checked against the schema and submitted the same way. Parameters are sent in
the form the task's schema declares, and only the ones the caller passes: unset optional
parameters are left to the platform's defaults.

The catalogue is fetched the first time a task is run, or earlier by ``fetch_catalogue()``.
It is then held by the underlying ``DiscoveryClient``, so repeated runs are served
from there until its cache expires.
"""

from __future__ import annotations

import inspect
import keyword
from typing import Any, Literal, Optional, Union
from uuid import UUID

from evo.common import APIConnector, IContext

from .client import JobClient
from .discovery import DEFAULT_CACHE_TTL_SECONDS, DiscoveryClient
from .endpoints.models import TaskResource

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

    Empty when a parameter cannot have a keyword argument of its own: its normalised name
    is not an identifier, is a reserved word, is ``preview`` (an argument of ``run`` itself),
    or collides with another parameter's.
    """
    schema_name_by_python_name: dict[str, str] = {}
    for schema_name in (spec.parameters or {}).get("properties", {}):
        python_name = _normalise(schema_name)
        if (
            not python_name.isidentifier()
            or keyword.iskeyword(python_name)
            or python_name == "preview"
            or python_name in schema_name_by_python_name
        ):
            return {}
        schema_name_by_python_name[python_name] = schema_name
    return schema_name_by_python_name


def _signature_from_schema(spec: TaskResource) -> inspect.Signature:
    """Synthesise a keyword-only ``run(...)`` signature from a task's parameter schema.

    Required parameters come first, then optional ones (defaulting to their schema
    default or ``None``), then the engine's own ``preview`` flag. Parameters that cannot
    all be named as keyword arguments are accepted as ``**parameters`` instead.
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
    return inspect.Signature(parameters, return_annotation=dict)


def _check_parameter_names_against_schema(spec: TaskResource, parameters: dict[str, Any], label: str) -> None:
    """Raise ``TypeError`` if a required schema parameter is missing or a parameter is not in the schema.

    For parameters keyed by the schema's own names: ``arun``'s dictionary, and ``run``'s
    ``**parameters`` fallback. ``signature.bind`` does the same for ``run``'s keyword arguments.
    """
    schema = spec.parameters or {}
    properties: dict[str, Any] = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in parameters:
            raise TypeError(f"{label}.run(): missing required parameter {name!r}")
    for name in parameters:
        if name not in properties:
            hint = ". preview is not a task parameter: pass it to client.arun(...)" if name == "preview" else ""
            raise TypeError(f"{label}.run(): unexpected parameter {name!r}{hint}")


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
    available tasks and their parameter schemas. Calling it first also lets ``dir(client)``
    and ``help(client.<topic>.<task>.run)`` describe the tasks before any of them has run.

    :param context: An authenticated Evo context.
    :param cache_ttl_seconds: How long a discovered task catalogue is cached.
    """

    def __init__(self, context: IContext, *, cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS) -> None:
        self._org_id: UUID = context.get_org_id()
        self._connector: APIConnector = context.get_connector()
        self._discovery = DiscoveryClient(self._connector, self._org_id, cache_ttl_seconds=cache_ttl_seconds)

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
        """List the compute tasks this organization can run, with their parameter schemas.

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

    async def arun(self, topic: str, task: str, parameters: dict[str, Any], *, preview: bool = False) -> dict:
        """Run a task by name and wait for its results.

        ``parameters`` holds the task's parameters exactly as its schema names them, such as
        ``{"target-face-count": 1000}``, so a dictionary built from the published schema can
        be passed as is. Topic and task names may be spelled as the platform publishes them
        or with underscores.

        :param topic: The task topic.
        :param task: The task name.
        :param parameters: The task parameters, keyed by the names in the task's schema.
        :param preview: Opt in to running a preview task. Defaults to ``False``.

        :return: The results of the finished job.

        :raises AttributeError: If the topic does not advertise the task.
        :raises TypeError: If a required parameter is missing or a parameter is not in the task's schema.
        """
        spec = await self._resolve_spec(topic, task)
        _check_parameter_names_against_schema(spec, parameters, _task_label(spec))
        return await self._submit_and_wait(spec, dict(parameters), preview=preview)

    async def _run_with_python_names(self, topic: str, task: str, arguments: dict[str, Any]) -> dict:
        """Run a task with ``client.<topic>.<task>.run(...)``'s keyword arguments.

        The arguments are bound to the task's ``run`` signature, then renamed to the names
        the task's schema uses before they take the same path as ``arun``.
        """
        spec = await self._resolve_spec(topic, task)
        label = _task_label(spec)
        signature = _signature_from_schema(spec)
        try:
            bound = signature.bind(**arguments)
        except TypeError as error:
            # ``bind`` doesn't say which task was called, so name it as Python does for a
            # regular function. The original error adds nothing beyond its message, which
            # is kept, so its traceback is not chained.
            raise TypeError(f"{label}.run(): {error}") from None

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
            _check_parameter_names_against_schema(spec, schema_parameters, label)
        return await self._submit_and_wait(spec, schema_parameters, preview=preview)

    async def _submit_and_wait(self, spec: TaskResource, parameters: dict[str, Any], *, preview: bool) -> dict:
        """Submit parameters keyed by the schema's names and wait for the results."""
        job: JobClient[dict] = await JobClient.submit(
            connector=self._connector,
            org_id=self._org_id,
            topic=spec.topic,
            task=spec.name,
            parameters=parameters,
            result_type=dict,
            preview=preview,
        )
        return await job.wait_for_results()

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

    def __getattr__(self, name: str) -> _TaskProxy:
        if name.startswith("_"):
            raise AttributeError(name)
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
    """A single task; exposes a schema-shaped async ``run(...)``."""

    def __init__(self, client: ComputeClient, topic: str, task: str) -> None:
        self._client = client
        self._topic = topic
        self._task = task
        self.run = _make_run(client, topic, task)

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | {"run"})

    def __repr__(self) -> str:
        return f"<compute task {self._topic!r}.{_normalise(self._task)!r}>"


def _make_run(client: ComputeClient, topic: str, task: str):
    """Build the async ``run`` callable for a task proxy.

    If the task's schema has already been discovered, the callable advertises a synthesised
    signature for editor tab-completion. Otherwise it accepts generic keyword arguments and the
    schema is fetched on first call, after which the callable re-describes itself. Either way
    discovery is never triggered by attribute access alone.
    """

    async def run(**parameters: Any) -> dict:
        try:
            return await client._run_with_python_names(topic, task, parameters)
        finally:
            # The first call populates the catalogue, so this callable can now describe itself.
            # Safe to repeat: it recomputes the same shape, or picks up a newer spec after a refresh.
            _describe_from_schema(run, client, topic, task)

    run.__name__ = "run"
    run.__qualname__ = f"{_normalise(task)}.run"
    _describe_from_schema(run, client, topic, task)
    return run


def _describe_from_schema(run: Any, client: ComputeClient, topic: str, task: str) -> None:
    """Shape ``run``'s signature and docstring from the task schema, if it has been discovered."""
    if (spec := client._peek_spec(topic, task)) is not None:
        run.__signature__ = _signature_from_schema(spec)
        run.__doc__ = spec.description or run.__doc__
