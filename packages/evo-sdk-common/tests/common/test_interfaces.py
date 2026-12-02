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

from __future__ import annotations

import unittest
from types import TracebackType

from pure_interface import Interface

from evo.common import HTTPHeaderDict, HTTPResponse, RequestMethod
from evo.common.interfaces import ITransport


class _IConnection(Interface):
    async def open(self) -> None: ...

    async def close(self) -> None: ...


class _TransportBase:
    def __init__(self) -> None:
        self.open_count = 0

    async def open(self) -> None:
        self.open_count += 1

    async def close(self) -> None:
        self.open_count -= 1

    async def __aenter__(self) -> _TransportBase:
        await self.open()
        return self

    async def __aexit__(
        self, exc_type: type[Exception] | None, exc_val: Exception | None, exc_tb: TracebackType | None
    ) -> None:
        await self.close()

    async def request(
        self,
        method: RequestMethod,
        url: str,
        headers: HTTPHeaderDict | None = None,
        post_params: list[tuple[str, str | bytes]] | None = None,
        body: object | str | bytes | None = None,
        request_timeout: int | float | tuple[int | float, int | float] | None = None,
    ) -> HTTPResponse:
        return HTTPResponse(status=200, data=b"response")


class TestTransportInterface(unittest.IsolatedAsyncioTestCase):
    async def test_multiple_inheritance_with_another_pure_interface(self) -> None:
        class CustomTransport(_TransportBase, ITransport, _IConnection):
            pass

        transport = CustomTransport()

        async with transport as opened:
            self.assertIs(opened, transport)
            self.assertEqual(1, transport.open_count)
            response = await transport.request(RequestMethod.GET, "https://example.com/")
            self.assertEqual(b"response", response.data)

        self.assertEqual(0, transport.open_count)

    async def test_adapt_custom_transport(self) -> None:
        class CustomTransport(_TransportBase, ITransport):
            pass

        transport = CustomTransport()
        adapted = ITransport.adapt(transport)

        await adapted.open()
        try:
            self.assertEqual(1, transport.open_count)
            response = await adapted.request(RequestMethod.GET, "https://example.com/")
            self.assertEqual(b"response", response.data)
        finally:
            await adapted.close()

        self.assertEqual(0, transport.open_count)
