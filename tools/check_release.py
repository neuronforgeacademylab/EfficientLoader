"""Verify the artifacts and write the checksums for a local or CI release."""

import argparse
import hashlib
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet


def check_paths(names: list[str]) -> None:
    excluded = {".git", ".venv", "__pycache__", "reports", "build", "dist", ".aws"}
    for name in names:
        path = PurePosixPath(name)
        if (
            path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
            or excluded.intersection(path.parts) or path.name.startswith(".env")
        ):
            raise ValueError(f"Unsafe or private archive path: {name}")
    if len(names) != len(set(names)):
        raise ValueError("Archive contains duplicate paths")


def check_metadata(raw: bytes, project: dict) -> None:
    message = BytesParser().parsebytes(raw)
    if (message["Name"], message["Version"]) != (project["name"], project["version"]):
        raise ValueError("Artifact name or version differs from pyproject.toml")
    if SpecifierSet(message["Requires-Python"]) != SpecifierSet(project["requires-python"]):
        raise ValueError("Artifact Python support differs from pyproject.toml")
    if message["License-Expression"] != project["license"]:
        raise ValueError("Artifact license differs from pyproject.toml")
    if set(message.get_all("License-File", [])) != set(project["license-files"]):
        raise ValueError("Artifact license files differ from pyproject.toml")
    urls = dict(value.split(", ", 1) for value in message.get_all("Project-URL", []))
    if urls != project["urls"]:
        raise ValueError("Artifact URLs differ from pyproject.toml")
    requirements = [Requirement(value) for value in message.get_all("Requires-Dist", [])]
    base = {value for value in requirements if value.marker is None}
    expected = {Requirement(value) for value in project["dependencies"]}
    if base != expected:
        raise ValueError("Artifact runtime requirements differ from pyproject.toml")
    if message["Description-Content-Type"] != "text/markdown" or not message.get_payload().strip():
        raise ValueError("Artifact is missing its Markdown package description")


def verify(directory: Path, root: Path, tag: str | None) -> None:
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    name, version = project["name"], project["version"]
    if tag is not None and tag != f"v{version}":
        raise ValueError(f"Release tag {tag!r} does not match v{version}")
    stem = f"{name}-{version}"
    wheel = directory / f"{stem}-py3-none-any.whl"
    sdist = directory / f"{stem}.tar.gz"
    candidates = {*directory.glob("*.whl"), *directory.glob("*.tar.gz"), *directory.glob("*.zip")}
    if candidates != {wheel, sdist}:
        raise ValueError(f"Expected only the {stem} wheel and source archive in {directory}")
    sources = {path.relative_to(root).as_posix(): path.read_bytes() for path in (root / name).glob("*.py")}
    if f"{name}/__init__.py" not in sources:
        raise ValueError("Package sources were not found")

    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        check_paths(names)
        if archive.testzip() is not None:
            raise ValueError("Wheel has a corrupt entry")
        if {path.split("/", 1)[0] for path in names} != {name, f"{stem}.dist-info"}:
            raise ValueError("Wheel includes an unexpected top-level directory")
        check_metadata(archive.read(f"{stem}.dist-info/METADATA"), project)
        for path in project["license-files"]:
            if archive.read(f"{stem}.dist-info/licenses/{path}") != (root / path).read_bytes():
                raise ValueError(f"Wheel license differs from checkout: {path}")
        for path, contents in sources.items():
            if archive.read(path) != contents:
                raise ValueError(f"Wheel source differs from checkout: {path}")

    with tarfile.open(sdist, mode="r:gz") as archive:
        members = archive.getmembers()
        check_paths([member.name for member in members])
        if any(
            PurePosixPath(member.name).parts[0] != stem or not (member.isfile() or member.isdir())
            for member in members
        ):
            raise ValueError("Source archive contains an unexpected root or entry type")
        for path in ("README.md", "CHANGELOG.md", project["readme"]["file"], "pyproject.toml"):
            archive.getmember(f"{stem}/{path}")
        with archive.extractfile(f"{stem}/PKG-INFO") as metadata:
            check_metadata(metadata.read(), project)
        for path in project["license-files"]:
            with archive.extractfile(f"{stem}/{path}") as license_file:
                if license_file.read() != (root / path).read_bytes():
                    raise ValueError(f"Source archive license differs from checkout: {path}")
        for path, contents in sources.items():
            with archive.extractfile(f"{stem}/{path}") as source:
                if source.read() != contents:
                    raise ValueError(f"Source archive differs from checkout: {path}")

    hashes = []
    for artifact in (wheel, sdist):
        with artifact.open("rb") as stream:
            hashes.append(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {artifact.name}\n")
    (directory / "SHA256SUMS").write_text("".join(hashes), encoding="utf-8", newline="\n")
    print(f"Verified {name} {version} wheel and source archive. Wrote {directory / 'SHA256SUMS'}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args()
    try:
        verify(args.directory, Path(__file__).resolve().parents[1], args.tag)
    except (KeyError, OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
