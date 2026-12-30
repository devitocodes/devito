from pathlib import Path

import pytest

from scripts.update_python_version import extend_support, latest_minor, supported_minor

ROOT = Path(__file__).resolve().parents[1]


def test_latest_minor():
    """Prereleases are ignored and minors are compared as numbers."""
    releases = [
        {'version': '3.16.0-alpha.3', 'stable': False},
        {'version': '3.9.25', 'stable': True},
        {'version': '3.15.3', 'stable': True},
        {'version': '2.7.18', 'stable': True},
    ]
    assert latest_minor(releases) == 15


@pytest.mark.parametrize('nreleases', [1, 2])
def test_extend_support(nreleases):
    """The current pyproject.toml can be extended to newer Python versions."""
    pyproject = (ROOT / 'pyproject.toml').read_text()
    current = supported_minor(pyproject)
    minor = current + nreleases

    updated = extend_support(pyproject, minor)

    assert supported_minor(updated) == minor
    for i in range(current, minor + 1):
        assert updated.count(f'"Programming Language :: Python :: 3.{i}"') == 1
    assert len(updated.splitlines()) == len(pyproject.splitlines()) + nreleases


def test_python_version_file():
    """Dependabot must resolve with the latest supported Python."""
    minor = supported_minor((ROOT / 'pyproject.toml').read_text())
    assert (ROOT / '.python-version').read_text().strip() == f'3.{minor}'
