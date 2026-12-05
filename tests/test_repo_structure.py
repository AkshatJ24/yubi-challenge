"""Repository layout, dependency pinning, and reproducibility checks.

Enforces the structural, lockfile, Docker digest pinning, source hygiene, and
README deliverables specified in PLAN.md §§0, 3, 4, and 17.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]

_LOCK_LINE_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_.\-]+==[A-Za-z0-9_.+!\-]+$")
_PYPROJECT_DEP_RE: re.Pattern[str] = re.compile(
    r"^[A-Za-z0-9_.\-]+(\[[A-Za-z0-9_,.\-]+\])?==[A-Za-z0-9_.+!\-]+$"
)
_EXPECTED_DATA_JSONS: frozenset[str] = frozenset(
    {
        "data/sample_instruments.json",
        "data/sample_curve.json",
        "data/sample_orderbook.json",
        "data/holidays_sample.json",
    }
)


def test_required_top_level_paths_exist() -> None:
    """Required repository files and directories exist at the repo root."""
    required_files = (
        "README.md",
        "Dockerfile",
        "pyproject.toml",
        "requirements.lock",
    )
    required_dirs = ("src", "tests")

    for rel in required_files:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Missing required file: {rel}"

    for rel in required_dirs:
        path = REPO_ROOT / rel
        assert path.is_dir(), f"Missing required directory: {rel}"


def test_submission_md_exists() -> None:
    """SUBMISSION.md must exist at the repo root before submission freeze."""
    submission_path = REPO_ROOT / "SUBMISSION.md"
    assert submission_path.is_file(), "Missing required file: SUBMISSION.md"


def test_lockfiles_strictly_pinned() -> None:
    """Every non-empty, non-comment line in both lockfiles uses strict ``==`` pins."""
    for lock_name in ("requirements.lock", "requirements-dev.lock"):
        lock_path = REPO_ROOT / lock_name
        assert lock_path.is_file(), f"Missing lockfile: {lock_name}"

        pinned_count = 0
        for line_no, raw_line in enumerate(
            lock_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            assert _LOCK_LINE_RE.fullmatch(line) is not None, (
                f"{lock_name}:{line_no} is not a strict == pin: {line!r}"
            )
            pinned_count += 1

        assert pinned_count > 0, f"{lock_name} contains no pinned dependencies"


def test_dockerfile_base_image_digest_pinned() -> None:
    """First FROM instruction in Dockerfile is pinned by ``@sha256:`` and not ``:latest``."""
    dockerfile = REPO_ROOT / "Dockerfile"
    assert dockerfile.is_file(), "Missing Dockerfile"

    first_from: str | None = None
    for raw_line in dockerfile.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("FROM "):
            first_from = line
            break

    assert first_from is not None, "Dockerfile has no FROM instruction"
    assert "@sha256:" in first_from, f"First FROM is not digest-pinned: {first_from!r}"
    assert ":latest" not in first_from.lower(), f"First FROM uses :latest: {first_from!r}"


def test_pyproject_dependencies_and_python_version_pinned() -> None:
    """pyproject.toml requires Python 3.12.* and pins every dependency with ``==``."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project")
    assert isinstance(project, dict), "pyproject.toml missing [project] table"

    assert project.get("requires-python") == "==3.12.*", (
        f"Expected requires-python == '==3.12.*', got {project.get('requires-python')!r}"
    )

    dependencies = project.get("dependencies")
    assert isinstance(dependencies, list) and len(dependencies) > 0, (
        "pyproject.toml [project.dependencies] must be a non-empty list"
    )
    for dep in dependencies:
        assert isinstance(dep, str) and _PYPROJECT_DEP_RE.fullmatch(dep.strip()) is not None, (
            f"Unpinned runtime dependency in pyproject.toml: {dep!r}"
        )

    optional = project.get("optional-dependencies", {})
    assert isinstance(optional, dict), "optional-dependencies must be a table"
    for group_name, group_deps in optional.items():
        assert isinstance(group_deps, list), f"optional-dependencies.{group_name} must be a list"
        for dep in group_deps:
            assert isinstance(dep, str) and _PYPROJECT_DEP_RE.fullmatch(dep.strip()) is not None, (
                f"Unpinned optional dependency in group {group_name!r}: {dep!r}"
            )


def test_src_has_no_tests_and_no_unexpected_json_tables() -> None:
    """src/ contains no test files and only the four synthetic sample JSON data files."""
    src_dir = REPO_ROOT / "src"
    pkg_dir = src_dir / "bondengine"
    assert pkg_dir.is_dir(), "Missing src/bondengine package directory"

    for path in src_dir.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        assert not (
            name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
        ), f"Test-like file found under src/: {path.relative_to(REPO_ROOT).as_posix()}"

    found_jsons = {
        path.relative_to(pkg_dir).as_posix() for path in pkg_dir.rglob("*.json") if path.is_file()
    }
    assert found_jsons == _EXPECTED_DATA_JSONS, (
        f"Unexpected JSON files under src/bondengine: "
        f"extra={sorted(found_jsons - _EXPECTED_DATA_JSONS)}, "
        f"missing={sorted(_EXPECTED_DATA_JSONS - found_jsons)}"
    )


def test_readme_contains_run_commands_and_minimum_word_count() -> None:
    """README.md documents both make run and raw Docker run commands with >= 400 words."""
    readme_path = REPO_ROOT / "README.md"
    content = readme_path.read_text(encoding="utf-8")

    assert "make run" in content, "README.md must mention 'make run'"
    raw_cmd = "docker build -t yubi-bond . && docker run --rm yubi-bond"
    assert raw_cmd in content, f"README.md must include exact command: {raw_cmd}"

    word_count = len(content.split())
    assert word_count >= 400, f"README.md has {word_count} words; expected at least 400"
