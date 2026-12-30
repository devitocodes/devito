"""
Extend the supported Python range to the latest stable CPython release.

Dependabot does not track Python itself, so this is run on a schedule by
`.github/workflows/python-release.yaml`, which opens a PR with the result.
"""
import json
import logging
import re
from pathlib import Path
from urllib.request import urlopen

logger = logging.getLogger(__name__)

# The Python builds available to actions/setup-python
MANIFEST = (
    'https://raw.githubusercontent.com/actions/python-versions/main/'
    'versions-manifest.json'
)


def latest_minor(releases: list) -> int:
    """
    The latest stable 3.x minor in `releases`, a list of dicts with the keys
    `version` (e.g. "3.14.2") and `stable`.
    """
    versions = [r['version'].split('.') for r in releases if r['stable']]
    return max(int(minor) for major, minor, *_ in versions if major == '3')


def supported_minor(pyproject: str) -> int:
    """The latest 3.x minor allowed by `requires-python`."""
    match = re.search(r'^requires-python = ".*<3\.(\d+)"$', pyproject, re.M)
    if match is None:
        raise ValueError("Expected `requires-python` to end with `<3.x`")
    return int(match.group(1)) - 1


def extend_support(pyproject: str, minor: int) -> str:
    """Allow, and add the classifiers for, all Python versions up to 3.`minor`."""
    current = supported_minor(pyproject)

    classifier = '  "Programming Language :: Python :: 3.{}",\n'
    last = classifier.format(current)
    if last not in pyproject:
        raise ValueError(f"Missing classifier for Python 3.{current}")
    new = ''.join(classifier.format(i) for i in range(current + 1, minor + 1))

    pyproject = pyproject.replace(last, last + new)
    return re.sub(
        r'^(requires-python = ".*<3\.)\d+"$', rf'\g<1>{minor + 1}"', pyproject,
        flags=re.M
    )


def main():
    """Update `pyproject.toml` and `.python-version` if there is a new release."""
    root = Path(__file__).resolve().parents[1]
    pyproject = root / 'pyproject.toml'
    content = pyproject.read_text()

    with urlopen(MANIFEST, timeout=60) as response:
        latest = latest_minor(json.load(response))

    if latest <= supported_minor(content):
        logger.info(f"Python 3.{latest} is already supported")
        return

    pyproject.write_text(extend_support(content, latest))
    (root / '.python-version').write_text(f'3.{latest}\n')
    logger.info(f"Extended support to Python 3.{latest}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
