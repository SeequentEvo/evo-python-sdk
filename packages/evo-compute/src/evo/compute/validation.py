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

"""Schema-driven validation of compute-task parameters before submission.

The generic engine shapes a task's ``run(...)`` call from its published JSON Schema.
This module validates the resolved payload against that schema before it is submitted,
so mistakes surface locally with actionable messages instead of as opaque platform
errors:

* **Shallow** (always on): required-field presence on the resolved payload. Signature
  binding in ``evo.compute.engine`` already rejects missing required keyword
  arguments; this adds the schema-driven guard that a required field wasn't supplied
  as ``None`` unless its schema permits null.
* **Deep** (opt-in): JSON Schema Draft 2020-12 constraints on known fields, including
  ``$ref`` / ``$defs`` resolution, discriminated unions and the ``format`` checks ``jsonschema`` can
  run without optional extras (such as ``uuid`` and ``date``). It checks the payload as it
  will be sent: UUIDs, dates, enums and tuples are first converted exactly as the submit
  request converts them, so a value that would be sent correctly is never rejected.

The schema comes from the platform, so it is never allowed to make the client fetch
anything: only references inside the task's own schema (``#/$defs/...``) are resolved, and
any other ``$ref`` is reported as a ``TaskSchemaError``. The same error is raised for any
other fault in the schema itself, such as an invalid ``pattern``. These rules apply to the
extra-field checks below too. Each schema is checked and compiled once, then reused for
later calls.

Extra fields follow each object's ``additionalProperties`` rule. Closed objects reject
them, schema-valued rules validate them, and explicitly open objects accept them silently.
When the rule is absent, reference resolution warns before forwarding them unchanged.

Reference leaves (properties carrying a ``reference_to`` annotation) are relaxed, because
the concrete object/attribute/file shape the schema declares is produced by the
reference-resolution layer rather than supplied by the caller. The relaxation is only as
wide as it has to be: a leaf transmitted as a scalar -- every one in the published
catalogue is a ``string`` URL -- keeps its declared type, so static hints and runtime
checks agree. A leaf declared as its resolved object or array form is relaxed to accept
any value, since the caller legitimately passes a bare reference instead. Everything else
in the schema is validated normally.

``unknown_annotation_keys`` backs the annotation-conformance test that fails CI if
the platform introduces a schema annotation the engine does not know how to handle.
"""

from __future__ import annotations

import functools
import json
import logging
import re
import reprlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from evo.common import APIConnector
from jsonschema import Draft202012Validator, ValidationError
from jsonschema.exceptions import SchemaError, UnknownType
from referencing import Registry
from referencing.exceptions import Unresolvable

from .endpoints.models import TaskResource
from .exceptions import ParameterValidationError, TaskSchemaError

__all__ = [
    "KNOWN_SCHEMA_ANNOTATIONS",
    "unknown_annotation_keys",
    "validate_parameters",
]

logger = logging.getLogger("compute.validation")


KNOWN_SCHEMA_ANNOTATIONS: frozenset[str] = frozenset(
    {
        "reference_to",
        "output",
        "supported_schemas",
        "file_extensions",
        "attribute_from",
        "attribute_path",
        "target",
        "discriminator",
        "composite",
    }
)
"""The closed set of non-JSON-Schema annotation keys the engine understands.

The annotation-conformance test fails if a schema uses any annotation outside this set,
flagging that the engine needs updating before the new task can be handled generically.

``composite`` names a sub-object the platform composes from several fields (for example,
the published ``kriging`` schema tags ``source.filter`` and ``target.filter`` with
``composite: filter``), and ``file_extensions`` lists expected filename suffixes on a
``reference_to: file`` parameter. Both are descriptive only: resolution and validation
already handle the nodes they mark, so the engine records the keys as understood rather
than reporting them as vocabulary drift.
"""


# Standard JSON Schema Draft 2020-12 keywords. Any dict key at a schema position that is
# neither one of these nor a KNOWN_SCHEMA_ANNOTATIONS entry is an unrecognised annotation.
_JSON_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {
        # Core
        "$schema",
        "$id",
        "$ref",
        "$anchor",
        "$dynamicRef",
        "$dynamicAnchor",
        "$vocabulary",
        "$comment",
        "$defs",
        "definitions",
        # Applicators
        "allOf",
        "anyOf",
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
        "prefixItems",
        "items",
        "additionalItems",
        "contains",
        "properties",
        "patternProperties",
        "additionalProperties",
        "propertyNames",
        "unevaluatedItems",
        "unevaluatedProperties",
        # Validation
        "type",
        "enum",
        "const",
        "multipleOf",
        "maximum",
        "exclusiveMaximum",
        "minimum",
        "exclusiveMinimum",
        "maxLength",
        "minLength",
        "pattern",
        "maxItems",
        "minItems",
        "uniqueItems",
        "maxContains",
        "minContains",
        "maxProperties",
        "minProperties",
        "required",
        "dependentRequired",
        # Meta-data
        "title",
        "description",
        "default",
        "deprecated",
        "readOnly",
        "writeOnly",
        "examples",
        # Format and content
        "format",
        "contentEncoding",
        "contentMediaType",
        "contentSchema",
    }
)

# Keywords whose value is itself a subschema.
_SUBSCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "additionalProperties",
        "unevaluatedProperties",
        "unevaluatedItems",
        "additionalItems",
        "contains",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "contentSchema",
    }
)
# Keywords whose value is a list of subschemas.
_SUBSCHEMA_LIST_KEYS: frozenset[str] = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
# Keywords whose value maps arbitrary names to subschemas (the names are not keywords).
_SUBSCHEMA_MAP_KEYS: frozenset[str] = frozenset(
    {"properties", "patternProperties", "dependentSchemas", "$defs", "definitions"}
)


def _iter_schema_nodes(node: Any) -> Iterator[dict[str, Any]]:
    """Yield every dict that occupies a *schema* position within ``node``.

    Recurses only through keywords that hold subschemas, so arbitrary names (property
    names, ``$defs`` keys) and data values (``enum``, ``default``) are never mistaken
    for schema keywords.
    """
    if not isinstance(node, dict):
        return
    yield node
    for key in _SUBSCHEMA_KEYS:
        if key in node:
            yield from _iter_schema_nodes(node[key])
    items = node.get("items")
    if isinstance(items, list):
        for sub in items:
            yield from _iter_schema_nodes(sub)
    elif isinstance(items, dict):
        yield from _iter_schema_nodes(items)
    for key in _SUBSCHEMA_LIST_KEYS:
        value = node.get(key)
        if isinstance(value, list):
            for sub in value:
                yield from _iter_schema_nodes(sub)
    for key in _SUBSCHEMA_MAP_KEYS:
        value = node.get(key)
        if isinstance(value, dict):
            for sub in value.values():
                yield from _iter_schema_nodes(sub)


def unknown_annotation_keys(schema: dict[str, Any] | None) -> set[str]:
    """Return schema keys that are neither standard JSON Schema nor a known annotation.

    Two callers, for two audiences. ``DiscoveryClient`` calls it
    on every fetched catalogue and *warns*, so a caller on an SDK that predates an annotation
    the platform now publishes learns that the schema is only partly interpreted rather than
    being blocked by it. The conformance test calls it on bundled schemas and *fails*, so the
    same drift stops a release rather than reaching users as a warning.

    :param schema: A task ``parameters`` or ``results`` JSON Schema (or ``None``).

    :return: The set of unrecognised annotation keys; empty when the schema only uses
        standard keywords and the closed annotation vocabulary.
    """
    unknown: set[str] = set()
    for node in _iter_schema_nodes(schema):
        for key in node:
            if key in _JSON_SCHEMA_KEYWORDS or key in KNOWN_SCHEMA_ANNOTATIONS:
                continue
            unknown.add(key)
    return unknown


# Types a reference is actually transmitted as, so its declared type still holds when the
# caller passes the reference itself. ``null`` is not among them: it says the leaf may be
# omitted, not that a reference travels as one.
_TRANSMITTED_REFERENCE_TYPES: frozenset[str] = frozenset({"string", "integer", "number", "boolean"})


def _relaxed_reference(node: dict[str, Any]) -> dict[str, Any]:
    """The strongest constraint a ``reference_to`` leaf can still be held to.

    Keeps the declared type as soon as one of its members is a form the reference travels
    as, and drops every constraint only when the leaf describes nothing but the resolved
    object the caller does not pass. A nullable declaration is kept whole either way, so
    ``["string", "null"]`` still admits both while ``["object", "null"]`` relaxes: after
    resolution that leaf holds a URL, which its declared object type would reject.
    """
    declared = node.get("type")
    types = [declared] if isinstance(declared, str) else declared if isinstance(declared, list) else []
    if not any(entry in _TRANSMITTED_REFERENCE_TYPES for entry in types):
        return {}
    return {"type": types[0] if len(types) == 1 else types}


def _relax_reference_leaves(node: Any) -> Any:
    """Deep-copy ``node``, relaxing any subschema carrying ``reference_to``.

    A ``reference_to`` leaf describes the resolved object/attribute/file form the schema
    wants, which the reference-resolution layer produces. The caller passes a reference, so
    the leaf keeps only what still applies to the reference itself (see
    ``_relaxed_reference``); presence is still enforced by the parent's ``required``.

    Recurses through the same schema positions as ``_iter_schema_nodes``, so a literal
    inside ``const``/``enum``/``default`` is copied untouched rather than rewritten.
    """
    if not isinstance(node, dict):
        return node
    if "reference_to" in node:
        return _relaxed_reference(node)
    relaxed = dict(node)
    for key in (*_SUBSCHEMA_KEYS, *_SUBSCHEMA_LIST_KEYS, *_SUBSCHEMA_MAP_KEYS, "items"):
        if key not in relaxed:
            continue
        value = relaxed[key]
        if key in _SUBSCHEMA_MAP_KEYS and isinstance(value, dict):
            relaxed[key] = {name: _relax_reference_leaves(sub) for name, sub in value.items()}
        elif isinstance(value, list):
            relaxed[key] = [_relax_reference_leaves(sub) for sub in value]
        else:
            relaxed[key] = _relax_reference_leaves(value)
    return relaxed


# No ``retrieve`` callable, so only references inside the task's own schema (``#/$defs/...``)
# resolve. Any other ``$ref`` raises instead of being fetched, because the schema comes from
# the server and must not be able to make the client open URLs or read local files.
_LOCAL_REFS_ONLY = Registry()

# Faults in the schema itself, as opposed to the payload, that ``jsonschema`` can raise
# while it checks a payload.
_SCHEMA_FAULTS = (Unresolvable, UnknownType, re.error)


@dataclass(frozen=True)
class _CompiledSchema:
    """A task's parameter schema, checked once and ready to validate payloads against."""

    validator: Draft202012Validator
    """Judges the schema as published, such as whether a field accepts ``None``."""

    relaxed_validator: Draft202012Validator
    """Deep validation, with ``reference_to`` leaves relaxed (see ``_relax_reference_leaves``)."""


def _new_validator(schema: dict[str, Any]) -> Draft202012Validator:
    return Draft202012Validator(schema, registry=_LOCAL_REFS_ONLY, format_checker=Draft202012Validator.FORMAT_CHECKER)


@functools.lru_cache(maxsize=128)
def _compile_schema_json(schema_json: str) -> _CompiledSchema:
    schema = json.loads(schema_json)
    Draft202012Validator.check_schema(schema)
    return _CompiledSchema(_new_validator(schema), _new_validator(_relax_reference_leaves(schema)))


def _compile(spec: TaskResource, label: str) -> _CompiledSchema:
    """Check and compile the task's parameter schema, reusing earlier work for the same schema."""
    return _compile_schema(spec.parameters or {}, label)


def _compile_schema(schema: dict[str, Any], label: str, *, skippable: bool = True) -> _CompiledSchema:
    """Check and compile a parameter schema, reusing earlier work for the same schema.

    Keyed on the schema's content, so a catalogue refresh that changes a schema compiles the
    new one, while an unchanged schema is never checked or relaxed again.
    """
    try:
        return _compile_schema_json(json.dumps(schema))
    except SchemaError as error:
        location = "/".join(str(part) for part in error.absolute_path) or "schema"
        raise _schema_error(label, f"{location}: {error.message}", skippable=skippable) from error


def _schema_error(label: str, detail: str, *, skippable: bool = True) -> TaskSchemaError:
    # The extra-field check runs while references are resolved, which validate=False doesn't skip.
    advice = (
        "Report this to the task's owner, or pass validate=False to skip the check."
        if skippable
        else "Report this to the task's owner."
    )
    return TaskSchemaError(
        f"{label}: the task's published parameter schema is invalid, so the parameters could not be "
        f"checked ({detail}). {advice}",
        task=label,
    )


def _describe_schema_fault(error: Exception) -> str:
    # The library messages for these embed the whole schema, so name just the fault.
    if isinstance(error, Unresolvable):
        return f"cannot resolve $ref {error.ref!r}; only references within the schema are followed"
    if isinstance(error, UnknownType):
        return f"unknown type {error.type!r}"
    return f"invalid pattern: {error}"


# Values echoed back in messages are bounded, so a large parameter can't flood logs.
_SHORT_REPR = reprlib.Repr()
_SHORT_REPR.maxstring = _SHORT_REPR.maxother = 80
_SHORT_REPR.maxlist = _SHORT_REPR.maxtuple = _SHORT_REPR.maxdict = _SHORT_REPR.maxset = 5


def _short_repr(value: Any) -> str:
    return _SHORT_REPR.repr(value)


def _bounded_message(error: ValidationError) -> str:
    """``jsonschema``'s own message, with any echoed copy of the value shortened."""
    full = repr(error.instance)
    short = _short_repr(error.instance)
    return error.message.replace(full, short) if full != short else error.message


# JSON Schema's names for the types a payload holds once it is in its wire form.
_JSON_TYPE_NAMES: dict[type, str] = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "number",
    list: "array",
    dict: "object",
    type(None): "null",
}


def _json_type_name(value: Any) -> str:
    return _JSON_TYPE_NAMES.get(type(value), type(value).__name__)


def _as_sent(parameters: dict[str, Any]) -> Any:
    """The payload as the platform receives it: serialised as the submit request does, as plain JSON."""
    try:
        return json.loads(json.dumps(APIConnector._sanitize_for_serialization(parameters)))
    except (TypeError, ValueError):
        # The submit request can't serialise it either; check it as given so the schema
        # still reports what it can.
        return parameters


def _location(error: ValidationError) -> str:
    return ".".join(str(part) for part in error.absolute_path) or "parameters"


def _describe_union(error: ValidationError) -> str | None:
    """Describe a *discriminated* ``anyOf``/``oneOf`` failure, or ``None`` if it isn't discriminated.

    ``jsonschema`` only reports that the value matched no branch, and its own
    best-match heuristic routinely picks the wrong one -- telling someone building a
    spherical variogram that ``'scale' is a required property``. A ``discriminator``
    makes the intended branch knowable: it is the one whose sub-errors do not fault the
    discriminating property, so report that branch's real errors instead.
    """
    schema = error.schema if isinstance(error.schema, dict) else {}
    discriminator = schema.get("discriminator")
    # The compute catalogue names the tag directly (``"discriminator": "type"``); OpenAPI-style
    # schemas wrap the same name as ``{"propertyName": "type"}``.
    name = discriminator.get("propertyName") if isinstance(discriminator, dict) else discriminator
    if not isinstance(name, str) or not isinstance(error.instance, dict) or name not in error.instance:
        return None

    tag_path = (*error.absolute_path, name)
    branches: dict[Any, list[ValidationError]] = {}
    for sub in error.context:
        branches.setdefault(sub.schema_path[0], []).append(sub)
    matched = [subs for subs in branches.values() if all(tuple(sub.absolute_path) != tag_path for sub in subs)]
    if len(matched) == 1:
        return "; ".join(_describe(sub) for sub in matched[0])
    if matched:
        # Two or more branches accept the discriminator value (the tags aren't mutually
        # exclusive), so the intended one can't be singled out. Decline, and let the generic
        # "not valid under any of the given schemas" message stand rather than guess.
        return None

    # No branch accepted the tag, so the tag itself is the problem.
    allowed: list[Any] = []
    for sub in error.context:
        if tuple(sub.absolute_path) != tag_path:
            continue
        if sub.validator == "const":
            allowed.append(sub.validator_value)
        elif sub.validator == "enum":
            allowed.extend(sub.validator_value)
    if not allowed:
        return None
    values = ", ".join(repr(value) for value in dict.fromkeys(allowed))
    return f"{'.'.join(str(part) for part in tag_path)}: must be one of [{values}], got {_short_repr(error.instance[name])}"


def _describe(error: ValidationError) -> str:
    """Map a ``jsonschema.ValidationError`` to a short, actionable message."""
    location = _location(error)
    if error.validator == "required":
        instance = error.instance if isinstance(error.instance, dict) else {}
        missing = [name for name in (error.validator_value or []) if name not in instance]
        names = ", ".join(repr(name) for name in missing) or error.message
        # Unprefixed at the top level, where the location adds nothing.
        prefix = f"{location}: " if error.absolute_path else ""
        return f"{prefix}missing required parameter(s): {names}"
    if error.validator in {"anyOf", "oneOf"} and error.context:
        if (described := _describe_union(error)) is not None:
            return described
    if error.validator == "type":
        expected = error.validator_value
        expected_str = expected if isinstance(expected, str) else " or ".join(expected)
        return f"{location}: expected type {expected_str}, got {_json_type_name(error.instance)}"
    if error.validator == "enum":
        allowed = ", ".join(repr(value) for value in error.validator_value)
        return f"{location}: must be one of [{allowed}], got {_short_repr(error.instance)}"
    return f"{location}: {_bounded_message(error)}"


def _default_label(spec: TaskResource) -> str:
    return f"{spec.topic}.{spec.name.replace('-', '_')}"


def _permits_null(compiled: _CompiledSchema, prop_schema: Any) -> bool:
    """Whether a property's subschema accepts ``None``.

    Evaluated in the root schema's scope so ``$ref``, ``allOf`` and bare schemas are
    judged exactly as deep validation would judge them. A required-but-nullable field
    (``Optional[X]`` with no default) has ``None`` as a real value, not a missing one.
    """
    return compiled.validator.evolve(schema=prop_schema).is_valid(None)


def _validate_required(spec: TaskResource, parameters: dict[str, Any], label: str, operation: str = "run") -> None:
    """Shallow check: every required field is supplied, and not as ``None`` unless nullable."""
    schema = spec.parameters or {}
    properties = schema.get("properties", {}) or {}
    required = schema.get("required", []) or []
    missing = sorted(name for name in required if name not in parameters)
    passed_none = sorted(name for name in required if name in parameters and parameters[name] is None)
    if passed_none:
        # Only compiled when needed, so a call that passes no ``None`` never depends on the
        # schema being well formed.
        compiled = _compile(spec, label)
        try:
            passed_none = [name for name in passed_none if not _permits_null(compiled, properties.get(name, {}))]
        except _SCHEMA_FAULTS as error:
            raise _schema_error(label, _describe_schema_fault(error)) from error
    if missing or passed_none:
        errors = [f"missing required parameter {name!r}" for name in missing]
        errors += [f"parameter {name!r} must not be None" for name in passed_none]
        summary = []
        if missing:
            summary.append(f"missing required parameter(s): {', '.join(missing)}")
        if passed_none:
            summary.append(f"required parameter(s) must not be None: {', '.join(passed_none)}")
        raise ParameterValidationError(f"{label}.{operation}(): {'; '.join(summary)}", task=label, errors=errors)


def _warn_unknown_fields(
    node: dict[str, Any],
    value: dict[str, Any],
    path: list[str],
    label: str,
    *,
    root: dict[str, Any] | None = None,
    operation: str = "run",
) -> None:
    """Check extra fields and warn only when the schema leaves their policy unspecified."""
    properties = node.get("properties")
    additional = node.get("additionalProperties")
    patterns = node.get("patternProperties", {}) or {}
    try:
        unknown = sorted(
            (
                name
                for name in value
                if name not in (properties or {}) and not any(re.search(pattern, str(name)) for pattern in patterns)
            ),
            key=str,
        )
    except re.error as error:
        raise _schema_error(label, _describe_schema_fault(error), skippable=False) from error
    if not unknown or additional is True:
        return
    location = ".".join(str(part) for part in path) or "parameters"
    if additional is False:
        message = f"{location}: unexpected parameter(s): {', '.join(repr(name) for name in unknown)}"
        raise ParameterValidationError(f"{label}.{operation}(): {message}", task=label, errors=[message])
    if isinstance(additional, dict):
        # Judged in the root schema's scope so ``$ref`` resolves, with the same local-refs-only
        # rule and cache as deep validation.
        validator = _compile_schema(node if root is None else root, label, skippable=False).relaxed_validator.evolve(
            schema={"type": "object", "additionalProperties": _relax_reference_leaves(additional)}
        )
        try:
            errors = sorted(
                validator.iter_errors(_as_sent({name: value[name] for name in unknown})),
                key=lambda error: [str(part) for part in error.absolute_path],
            )
        except _SCHEMA_FAULTS as error:
            raise _schema_error(label, _describe_schema_fault(error), skippable=False) from error
        if errors:
            prefix = f"{location}." if path else ""
            messages = [f"{prefix}{_describe(error)}" for error in errors]
            raise ParameterValidationError(
                f"{label}.{operation}(): parameters do not match the task schema:\n  - " + "\n  - ".join(messages),
                task=label,
                errors=messages,
            )
        return
    logger.warning(
        "%s: the task catalogue does not describe these fields at %s: %s. "
        "Their values are to be submitted as is. Check the field names and supply values ready for the service.",
        label,
        location,
        ", ".join(repr(name) for name in unknown),
    )


def _validate_deep(spec: TaskResource, parameters: dict[str, Any], label: str, operation: str = "run") -> None:
    """Check the published constraints on the payload as it will be sent, relaxing only reference input shapes."""
    validator = _compile(spec, label).relaxed_validator
    try:
        # Rendered parts keep the key uniformly typed: raw paths mix str and int and won't sort.
        errors = sorted(
            validator.iter_errors(_as_sent(parameters)),
            key=lambda error: [str(part) for part in error.absolute_path],
        )
    except _SCHEMA_FAULTS as error:
        raise _schema_error(label, _describe_schema_fault(error)) from error
    if errors:
        messages = [_describe(error) for error in errors]
        detail = "\n  - ".join(messages)
        raise ParameterValidationError(
            f"{label}.{operation}(): parameters do not match the task schema:\n  - {detail}",
            task=label,
            errors=messages,
        )


def validate_parameters(
    spec: TaskResource,
    parameters: dict[str, Any],
    *,
    deep: bool = False,
    task_label: str | None = None,
    operation: str = "run",
) -> None:
    """Validate a resolved parameter payload against a task's schema.

    :param spec: The discovered task, carrying its ``parameters`` JSON Schema.
    :param parameters: The resolved payload about to be submitted.
    :param deep: When ``True``, check the full JSON Schema Draft 2020-12 constraints.
    :param task_label: A ``topic.task`` label for error messages; derived from ``spec``
        when omitted.
    :param operation: The method named in error messages, such as ``run`` or ``submit``.

    :raises ParameterValidationError: If the payload is missing a required field or, when
        ``deep`` is set, fails schema validation.
    :raises TaskSchemaError: If the task's published schema is itself invalid, so the
        payload could not be checked against it.
    """
    label = task_label or _default_label(spec)
    _validate_required(spec, parameters, label, operation)
    if deep:
        _validate_deep(spec, parameters, label, operation)
