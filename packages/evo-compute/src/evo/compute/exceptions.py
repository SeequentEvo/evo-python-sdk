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

from __future__ import annotations

import copy
from http import HTTPStatus

from evo.common.exceptions import BaseTypedError, EvoAPIException, EvoClientException

TRANSIENT_HTTP_STATUSES = frozenset(
    {
        HTTPStatus.REQUEST_TIMEOUT,
        HTTPStatus.TOO_EARLY,
        HTTPStatus.TOO_MANY_REQUESTS,
        HTTPStatus.INTERNAL_SERVER_ERROR,
        HTTPStatus.BAD_GATEWAY,
        HTTPStatus.SERVICE_UNAVAILABLE,
        HTTPStatus.GATEWAY_TIMEOUT,
    }
)
"""HTTP statuses that indicate a temporary failure, after which an idempotent request may succeed if retried."""


class TransientAPIError(EvoAPIException):
    """Raised when a Compute API request fails with a temporary error (see ``TRANSIENT_HTTP_STATUSES``).

    Retrying is only safe for idempotent requests, such as checking a job's status. The original error is
    available as ``__cause__``.
    """

    @classmethod
    def from_error(cls, error: EvoAPIException) -> TransientAPIError:
        return cls(status=error.status, reason=error.reason, content=error.content, headers=error.headers)


class JobError(BaseTypedError):
    """Raised when a job fails."""

    def copy(self) -> JobError:
        """Return a copy of the error.

        Job result responses are cached so that they can be retrieved multiple times without
        re-fetching. This method is used to create a copy of an error result so that it can be
        raised from a cached copy without modifying the original.

        :return: A copy of the error.
        """
        return JobError(
            status=self.status,
            reason=self.reason,
            content=copy.deepcopy(self.content),
            headers=self.headers.copy(),
        )


class JobPendingError(EvoClientException):
    """Raised when results are requested but the job is still pending."""

    def __init__(self, url: str, status: str) -> None:
        super().__init__(f"Job at {url} is still pending with status: {status}")


class ParameterValidationError(EvoClientException, ValueError):
    """Raised when task parameters fail validation against the task's schema.

    Subclasses ``EvoClientException`` and ``ValueError``. ``errors`` holds one actionable
    message per individual validation failure; ``task`` is the ``topic.task`` label when known.

    :param message: Summary message describing the validation failure(s).
    :param task: The ``topic.task`` label of the task whose parameters failed validation.
    :param errors: Path-prefixed descriptions for each individual validation failure.
    """

    task: str | None
    """The ``topic.task`` label for the task being validated, when known."""

    errors: list[str]
    """Actionable messages for each individual parameter validation failure."""

    def __init__(self, message: str, *, task: str | None = None, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.task = task
        self.errors = errors or []


class TaskSchemaError(EvoClientException):
    """Raised when a task's published parameter schema is itself invalid.

    The fault is in the schema the platform published, not in the caller's parameters, so
    the parameters could not be checked. Examples are a ``$ref`` that points outside the
    schema or to nothing, an invalid ``pattern``, or an unknown ``type``.

    :param message: Description of what is wrong with the schema.
    :param task: The ``topic.task`` label of the task whose schema is invalid.
    """

    task: str | None
    """The ``topic.task`` label for the task whose schema is invalid, when known."""

    def __init__(self, message: str, *, task: str | None = None) -> None:
        super().__init__(message)
        self.task = task
