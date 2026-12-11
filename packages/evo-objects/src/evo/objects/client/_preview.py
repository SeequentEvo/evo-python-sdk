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

import re
from collections.abc import Sequence


def normalize_flags(flags: Sequence[str]) -> tuple[str, ...]:
    """Snapshot individual HTTP tokens; a single string denotes one flag."""
    flags = (flags,) if isinstance(flags, str) else tuple(flags)
    if any(not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", flag) for flag in flags):
        raise ValueError("Each preview flag must be a non-empty HTTP token")
    return tuple(dict.fromkeys(flags))


def write_headers(flags: tuple[str, ...]) -> dict[str, str]:
    return {"API-Preview": ", ".join(flags)} if flags else {}
