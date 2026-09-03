"""Deploy the application package to a running Vespa config server.

Vespa's deploy API takes a zipped application directory, so this is a zip and a POST. The
``vespa`` CLI does the same thing and would be another install to keep in step with the
container version.

Run it after ``docker compose up -d vespa`` and whenever a schema under ``app/schemas/``
or ``services.xml`` changes:

    uv run python -m corvid_harness.vespa.deploy
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx

APP_DIR = Path(__file__).parent / "app"
_DEPLOY_PATH = "/application/v2/tenant/default/prepareandactivate"


def package(app_dir: Path = APP_DIR) -> bytes:
    """Zip the application directory into the body Vespa expects.

    Built in memory: the package is a few kilobytes of XML and the schemas, and a temp file
    would only be something to clean up. Every file under ``app/`` is included, so adding a
    corpus schema needs no change here.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(app_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(app_dir).as_posix())
    return buffer.getvalue()


def deploy(config_url: str, app_dir: Path = APP_DIR) -> dict:
    """Prepare and activate the package, returning the config server's response.

    Synchronous and blocking: deployment is an operator action run from a terminal, not
    something the agent does mid-run. Vespa takes tens of seconds to activate a new
    schema, hence the long timeout.
    """
    response = httpx.post(
        f"{config_url.rstrip('/')}{_DEPLOY_PATH}",
        content=package(app_dir),
        headers={"Content-Type": "application/zip"},
        timeout=300.0,
    )
    if response.is_error:
        # The status alone is useless here: a schema error and a malformed package both
        # come back 400, and the config server puts the actual reason in the body.
        msg = f"deploy failed ({response.status_code}): {response.text}"
        raise RuntimeError(msg)
    return response.json()


def main() -> None:
    from ..config import settings  # noqa: PLC0415 — CLI entry point only

    result = deploy(settings.vespa_config_url)
    print(result.get("message", result))


if __name__ == "__main__":
    main()


__all__ = ["APP_DIR", "deploy", "package"]
