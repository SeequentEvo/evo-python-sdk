<p align="center"><a href="https://seequent.com" target="_blank"><picture><source media="(prefers-color-scheme: dark)" srcset="https://developer.seequent.com/img/seequent-logo-dark.svg" alt="Seequent logo" width="400" /><img src="https://developer.seequent.com/img/seequent-logo.svg" alt="Seequent logo" width="400" /></picture></a></p>
<p align="center">
    <a href="https://pypi.org/project/evo-compute/"><img alt="PyPI - Version" src="https://img.shields.io/pypi/v/evo-compute" /></a>
    <a href="https://github.com/SeequentEvo/evo-python-sdk/actions/workflows/run-all-tests.yaml"><img src="https://github.com/SeequentEvo/evo-python-sdk/actions/workflows/run-all-tests.yaml/badge.svg" alt="" /></a>
</p>
<p align="center">
    <a href="https://developer.seequent.com/" target="_blank">Seequent Developer Portal</a>
    &bull; <a href="https://community.seequent.com/group/19-evo" target="_blank">Seequent Community</a>
    &bull; <a href="https://seequent.com" target="_blank">Seequent website</a>
</p>

# Evo Compute Task Client

The Compute Task API provides the ability to execute computation tasks in Evo that require variable, on-demand processing power. Building the Compute Task API into your application can enable fast processing of long running, or resource intensive operations, without depending on the end user's physical hardware.

Tasks are created, triggering a job to be executed asynchronously within a specific topic for your organization, and can be monitored throughout their execution lifecycle.

## Pre-requisites

* Python 3.11.5 or higher
* An [application registered in Bentley](https://developer.bentley.com/register/?product=seequent-evo)

## Installation

```shell
pip install evo-compute
```

## Usage

See [the evo-sdk-common documentation](https://github.com/SeequentEvo/evo-python-sdk/blob/main/packages/evo-sdk-common/README.md)
for information on how to authenticate, then select the organisation, hub and workspace that you would like to use.

### Interacting with the Compute Task API

To get up and running quickly with the Evo Compute Task SDK, start by configuring your
[environment and API connector](https://github.com/SeequentEvo/evo-python-sdk/blob/main/packages/evo-sdk-common/docs/quickstart.md).

For some interactive Jupyter notebook examples, see the [examples folder](docs/examples).

### Running tasks through the generic engine

Authenticate and load inputs through the existing async SDK APIs, then use a client on
the same event loop:

```python
from evo.compute import ComputeClient

client = ComputeClient(manager)
result = await client.geostatistics.kriging.run(
    source=samples.attributes["grade"],
    target=target_model.attributes["kriged_grade"],
    variogram=variogram,
    neighborhood=search,
    preview=True,
)
dataframe = await result.to_dataframe()
```

Kriging opts into a handwritten runner with additional checks and native `KrigingResult`.
Its arguments use the same names as other estimation tasks: `neighborhood` and
`kriging_method`. Other tasks use the schema-driven generic surface.
`client.arun(topic, task, parameters)` uses the same runner, checks and result type as the
task's `run(...)` method, including for tasks absent from the snapshot. Its `parameters` use
the names in the task's schema rather than the Python argument names, so Kriging's filters
and diagnostics go inside `source` and `target` there.
Preview is off by default on every path; pass `preview=True` to opt in.
The existing lowercase task modules and `await tasks.run(manager, parameters)` API are unchanged.

### Static typing for the generic engine

`ComputeClient` resolves `client.<topic>.<task>.run(...)` from the live task catalogue, so
there is no hand-written code for a type checker to read. A generated type stub gives
editors completion, signature help and parameter checking for every task in a checked-in
catalogue snapshot, while execution stays fully generic. See
[stubs/README.md](stubs/README.md) for how to regenerate it and refresh the snapshot.

For compatible neighborhood schemas, generated client signatures accept the
existing `SearchNeighborhood` model alongside schema-shaped dictionaries. Its native
`Ellipsoid`, ranges and rotation objects keep their existing serialization; the type hints
describe behavior the resolver already supports. Matching is based on serialized field
structure, not a task or schema name. Unrelated models and malformed dictionaries are still
rejected by the type checkers.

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
