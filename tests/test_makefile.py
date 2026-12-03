# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The dev registration of the Makefile must register the routes that appinfo/info.xml declares."""

import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
# `make register*` passes JSON_INFO to `occ app_api:app:register --json-info`. AppAPI answers a proxied request whose
# path matches none of the registered routes with a 404 and a debug-level log line, so a route that info.xml has and
# the Makefile lacks makes its action fail without a trace at the default log level.
PRINT_JSON_INFO = 'print-json-info:\n\t@printf "%s\\n" $(JSON_INFO)\n'
ACCESS_LEVELS = {"PUBLIC": 0, "USER": 1, "ADMIN": 2}


def makefile_routes(tmp_path: Path) -> list[tuple[str, str, int]]:
    make = shutil.which("make")
    if make is None:
        pytest.skip("make is not installed")
    fragment = tmp_path / "print-json-info.mk"
    fragment.write_text(PRINT_JSON_INFO)
    info = subprocess.run(  # noqa: S603 -- the command is this fixed one and the fragment written above
        [make, "-s", "-f", "Makefile", "-f", str(fragment), "print-json-info"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted((route["url"], route["verb"], route["access_level"]) for route in json.loads(info)["routes"])


def info_xml_routes() -> list[tuple[str, str, int]]:
    # info.xml is the repository's own file.
    routes = ET.parse(ROOT / "appinfo" / "info.xml").findall("./external-app/routes/route")  # noqa: S314
    return sorted(
        (route.findtext("url"), route.findtext("verb"), ACCESS_LEVELS[route.findtext("access_level")])
        for route in routes
    )


def test_makefile_registers_the_routes_of_info_xml(tmp_path: Path):
    assert makefile_routes(tmp_path) == info_xml_routes()
