"""Optional offline reader for a ROS 2 joint trajectory controller state topic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .holds import Row

STATE_TYPE = "control_msgs/msg/JointTrajectoryControllerState"


def _positions(msg: Any, names: list[str]) -> tuple[list[float], list[float]]:
    # Prefer the current pair as a unit. Never combine old and new fields.
    for desired, actual in (("reference", "feedback"), ("desired", "actual")):
        target = getattr(getattr(msg, desired, None), "positions", [])
        state = getattr(getattr(msg, actual, None), "positions", [])
        if len(target) or len(state):
            if len(target) != len(names) or len(state) != len(names):
                raise ValueError("need one target and measured position per joint")
            return list(state), list(target)
    raise ValueError("record the controller reference and feedback positions")


def controller_rows(path: Path, topic: str | None) -> tuple[list[str], list[Row], str]:
    """Read one self-describing bag as a replay, using controller header times."""
    try:
        from rosbags.highlevel import AnyReader, AnyReaderError
        from rosbags.rosbag2 import ReaderError
        from rosbags.serde import SerdeError
        from rosbags.typesys import TypesysError
    except ImportError as exc:
        raise ValueError("install stopfit[ros] to compare ROS 2 bags") from exc
    names: list[str] = []
    rows: list[Row] = []
    first: int | None = None
    try:
        with AnyReader([path]) as reader:
            states = [c for c in reader.connections if c.msgtype == STATE_TYPE]
            topics = sorted({c.topic for c in states})
            if not topics:
                raise ValueError(f"no {STATE_TYPE} in {path.name}")
            if topic is None and len(topics) == 1:
                topic = topics[0]
            if topic is None or topic not in topics:
                raise ValueError(f"select a --topic in {path.name} from {topics!r}")
            selected = [c for c in states if c.topic == topic]
            for connection, _, data in reader.messages(connections=selected):
                msg: Any = reader.deserialize(data, connection.msgtype)
                joints = list(msg.joint_names)
                if not names:
                    if (
                        not joints
                        or len(set(joints)) != len(joints)
                        or any(not j.strip() for j in joints)
                    ):
                        raise ValueError("expected unique nonempty joint names")
                    names = joints
                if joints != names:
                    raise ValueError("joint names or order changed during the replay")
                stamp = msg.header.stamp
                if not 0 <= stamp.nanosec < 1_000_000_000:
                    raise ValueError("invalid controller header timestamp")
                ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
                if first is None:
                    first = ns
                state, target = _positions(msg, names)
                rows.append(("0", (ns - first) * 1e-9, state, target))
    except (
        AnyReaderError,
        ReaderError,
        SerdeError,
        TypesysError,
        KeyError,
        AttributeError,
        AssertionError,
    ) as exc:
        raise ValueError(
            f"cannot decode {path.name}. Use a ROS 2 bag with embedded message definitions or export CSV"
        ) from exc
    if not rows:
        raise ValueError("selected topic contains no controller states")
    return names, rows, topic
