"""Read kernel limits through the process's mounted cgroup hierarchy."""

import re
from pathlib import Path, PurePosixPath


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def integer(value: str) -> int | None:
    # Kernel counters and launcher hints fit comfortably in a 64-bit integer.
    if value.isascii() and value.isdecimal() and len(value) <= 20:
        return int(value)
    return None


def _unescape(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def directories(memberships: str, mountinfo: str) -> dict[str, tuple[Path, ...]]:
    groups = {}
    for line in memberships.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, group = parts
        path = PurePosixPath(group)
        if path.is_absolute() and ".." not in path.parts:
            for controller in controllers.split(","):
                groups[controller] = path

    result: dict[str, list[Path]] = {}
    for line in mountinfo.splitlines():
        before, separator, after = line.partition(" - ")
        fields, filesystem = before.split(), after.split()
        if not separator or len(fields) < 5 or len(filesystem) < 3:
            continue
        kind, _, options = filesystem[:3]
        if kind not in {"cgroup", "cgroup2"}:
            continue
        root = PurePosixPath(_unescape(fields[3]))
        mount = Path(_unescape(fields[4]))
        if not root.is_absolute() or not mount.is_absolute() or ".." in mount.parts:
            continue
        controllers = ("",) if kind == "cgroup2" else options.split(",")
        for controller in controllers:
            group = groups.get(controller)
            if group is None:
                continue
            if group.is_relative_to(root):
                relative = group.relative_to(root)
            elif root != PurePosixPath("/"):
                # A cgroup namespace can expose paths relative to the mounted subtree.
                relative = group.relative_to("/")
            else:
                continue
            leaf = mount.joinpath(*relative.parts)
            try:
                if not leaf.is_dir():
                    continue
            except OSError:
                continue
            paths = result.setdefault(controller, [])
            paths.extend([leaf, *(parent for parent in leaf.parents if parent.is_relative_to(mount))])
    return {key: tuple(dict.fromkeys(paths)) for key, paths in result.items()}


def _quota(group: Path, unified: bool) -> int | None:
    if unified:
        values = read(group / "cpu.max").split()
        if len(values) != 2:
            return None
        quota, period = map(integer, values)
    else:
        quota = integer(read(group / "cpu.cfs_quota_us"))
        period = integer(read(group / "cpu.cfs_period_us"))
    return max(1, quota // period) if quota is not None and period else None


def cpu_limits(groups: dict[str, tuple[Path, ...]]) -> list[int]:
    limits = []
    for controller in ("", "cpu"):
        for group in groups.get(controller, ()):
            quota = _quota(group, controller == "")
            if quota is not None:
                limits.append(quota)
    return limits


def memory_limits(groups: dict[str, tuple[Path, ...]]) -> list[tuple[int, int | None]]:
    limits = []
    for controller in ("", "memory"):
        for group in groups.get(controller, ()):
            if controller == "":
                usage = integer(read(group / "memory.current"))
                names = ("memory.max", "memory.high")
            else:
                usage = integer(read(group / "memory.usage_in_bytes"))
                names = ("memory.limit_in_bytes",)
            for name in names:
                limit = integer(read(group / name))
                if limit is not None and limit < 1 << 60:
                    limits.append((limit, usage))
    return limits


def process_slots(groups: dict[str, tuple[Path, ...]]) -> int | None:
    slots = []
    for controller in ("", "pids"):
        for group in groups.get(controller, ()):
            limit = integer(read(group / "pids.max"))
            usage = integer(read(group / "pids.current"))
            if limit is not None and usage is not None:
                slots.append(max(0, limit - usage))
    return min(slots, default=None)
