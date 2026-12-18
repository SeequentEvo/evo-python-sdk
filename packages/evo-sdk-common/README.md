<p align="center"><a href="https://seequent.com" target="_blank"><picture><source media="(prefers-color-scheme: dark)" srcset="https://developer.seequent.com/img/seequent-logo-dark.svg" alt="Seequent logo" width="400" /><img src="https://developer.seequent.com/img/seequent-logo.svg" alt="Seequent logo" width="400" /></picture></a></p>
<p align="center">
    <a href="https://pypi.org/project/evo-sdk-common/"><img alt="PyPI - Version" src="https://img.shields.io/pypi/v/evo-sdk-common" /></a>
    <a href="https://github.com/SeequentEvo/evo-python-sdk/actions/workflows/run-all-tests.yaml"><img src="https://github.com/SeequentEvo/evo-python-sdk/actions/workflows/run-all-tests.yaml/badge.svg" alt="" /></a>
</p>
<p align="center">
    <a href="https://developer.seequent.com/" target="_blank">Seequent Developer Portal</a>
    &bull; <a href="https://community.seequent.com/group/19-evo" target="_blank">Seequent Community</a>
    &bull; <a href="https://seequent.com" target="_blank">Seequent website</a>
</p>

# Evo SDK Common

Evo SDK Common is a Python package that establishes a common framework for use by client libraries that interact
with Seequent Evo APIs. It can also be used to power arbitrary API requests to Seequent Evo APIs, where an existing
client SDK may not exist yet.

## Pre-requisites

* Python 3.11.5 or higher
* An [application registered in Bentley](https://developer.bentley.com/register/?product=seequent-evo)

## Installation

```shell
pip install evo-sdk-common
```

To use the SDK within a Jupyter notebook, include the `notebooks` optional dependency:

```shell
pip install evo-sdk-common[notebooks]
```

## Usage

See the [Getting Started](docs/quickstart.md) guide to learn how to use this library. There is more detailed information about authentication options in the [OAuth examples](docs/oauth.md), and a selection of interactive Jupyter notebooks in the [examples folder](docs/examples).

Here's a small example from the [Getting Started](docs/quickstart.md) guide showing to use `evo-sdk-common` to list the
organizations you have access to:

```python
from evo.aio import AioTransport
from evo.oauth import OAuthConnector, AuthorizationCodeAuthorizer
from evo.discovery import DiscoveryAPIClient
from evo.common import APIConnector
import asyncio

transport = AioTransport(user_agent="Your Application Name")
connector = OAuthConnector(transport=transport, client_id="<YOUR_CLIENT_ID>")
authorizer = AuthorizationCodeAuthorizer(oauth_connector=connector, redirect_url="http://localhost:3000/signin-callback")

async def main():
    await authorizer.login()
    await discovery()

async def discovery():
    async with APIConnector("https://discover.api.seequent.com", transport, authorizer) as api_connector:
        discovery_client = DiscoveryAPIClient(api_connector)
        organizations = await discovery_client.list_organizations()
        print("Organizations:", organizations)

asyncio.run(main())
```

## API previews

Use `preview_flags` to select previews for one client without changing other clients using the same connector
or context. Supply one flag name or a sequence of names provided by the service. For example, with the Object
and File SDKs installed:

```python
from evo.files import FileAPIClient
from evo.objects import ObjectAPIClient

objects = ObjectAPIClient.from_context(context, preview_flags=["example-a", "example-b"])
files = FileAPIClient.from_context(context, preview_flags="example-c")
default_objects = ObjectAPIClient.from_context(context)
```

The first client sends `API-Preview: example-a, example-b` on every API request, including reads and writes.
The second sends only `example-c`; the third adds no flags. Names must be non-empty HTTP tokens. Duplicates
are removed in order. Requests to obtain or renew storage URLs use the client's flags, but uploads and downloads
directly to storage do not.

Client flags replace any `API-Preview` default on the connector. An explicit Workspace `api_preview` argument
overrides the selection for that request only. `JobClient.submit` keeps the same selection for the returned job.

The legacy `opt-in` flag requests every preview feature on an endpoint, including features added later.
Passing `preview=True` to any SDK client or helper, or including `opt-in` in any client's `preview_flags`,
emits a `DeprecationWarning`. The client sends only `opt-in`, ignoring any named flags.
Use named `preview_flags` instead.

`evo.compute.tasks.run` also accepts `preview_flags`, for example `preview_flags=["geostatistics-preview"]` for
geostatistics tasks that are still in preview.

## Contributing

For instructions on contributing to the development of this library, please refer to the [evo-python-sdk documentation](https://github.com/seequentevo/evo-python-sdk).

## License

The Python SDK for Evo is open source and licensed under the [Apache 2.0 license.](./LICENSE.md).

Copyright © 2025 Bentley Systems, Incorporated.

Licensed under the Apache License, Version 2.0 (the "License").
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
