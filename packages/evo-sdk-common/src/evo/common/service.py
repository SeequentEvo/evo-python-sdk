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

import sys
from collections.abc import Sequence

from .connector import APIConnector
from .data import Environment
from .interfaces import IContext

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

__all__ = ["BaseAPIClient"]


class BaseAPIClient:
    """Base class that may be used for individual API clients.

    Defines including cache management and environment variables.
    """

    def __init__(self, environment: Environment, connector: APIConnector, *, preview_flags: Sequence[str] = ()) -> None:
        """
        :param environment: The environment object
        :param connector: The connector object.
        :param preview_flags: Pass one flag name or a sequence of names to opt in to specific preview features.
            The client sends the flags as a comma-separated list in the ``API-Preview`` header on each API request.
        """
        self._environment = environment
        self._connector = connector.with_preview_flags(preview_flags)

    @classmethod
    def from_context(cls, context: IContext, *, preview_flags: Sequence[str] = ()) -> Self:
        """Creates an API client from the given context.

        :param context: The context to create the client from.
        :param preview_flags: Pass one flag name or a sequence of names to opt in to specific preview features.
            The client sends the flags as a comma-separated list in the ``API-Preview`` header on each API request.
        :return: The created API client.
        """
        return cls(
            environment=context.get_environment(), connector=context.get_connector().with_preview_flags(preview_flags)
        )
