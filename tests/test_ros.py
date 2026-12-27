"""Small, generated CDR bags. No ROS installation or live middleware required."""

import numpy as np
import pytest

from stopfit import compare_replays
from stopfit.cli import main
from stopfit.ros import STATE_TYPE

bag = pytest.importorskip("rosbags.rosbag2")
types = pytest.importorskip("rosbags.typesys")
TOPIC = "/arm_controller/controller_state"


def write(path, *, mcap=False, legacy=False, topics=(TOPIC,), shift=0, defect=""):
    store = types.get_typestore(types.Stores.ROS2_HUMBLE)
    target, measured = ("desired", "actual") if legacy else ("reference", "feedback")
    # Only fields needed for this fixture. The bag stores its own type definition.
    definition = (
        "std_msgs/Header header\nstring[] joint_names\n"
        f"trajectory_msgs/JointTrajectoryPoint {target}\n"
        f"trajectory_msgs/JointTrajectoryPoint {measured}\n"
    )
    store.register(types.get_types_from_msg(definition, STATE_TYPE))
    classes = store.types
    plugin = bag.StoragePlugin.MCAP if mcap else bag.StoragePlugin.SQLITE3
    z = np.array([], dtype=float)

    def point(t):
        q = np.array([np.sin(3 * t) + 0.5 * np.cos(5 * t), np.cos(2 * t)])
        return classes["trajectory_msgs/msg/JointTrajectoryPoint"](
            q, z, z, z, classes["builtin_interfaces/msg/Duration"](0, 0)
        )

    with bag.Writer(path, version=9, storage_plugin=plugin) as writer:
        for topic in topics:
            conn = writer.add_connection(topic, STATE_TYPE, typestore=store)
            for i in range(401):
                t = i * 0.02
                # A large epoch, with storage times unrelated to the header.
                sec, nsec = divmod((i if defect != "stamp" else 0) * 20_000_000, 1_000_000_000)
                stamp = classes["builtin_interfaces/msg/Time"](1_700_000_000 + sec, nsec)
                header = classes["std_msgs/msg/Header"](stamp, "base")
                names = ["elbow", "wrist"]
                if defect == "order" and i > 200:
                    names.reverse()
                msg = classes[STATE_TYPE](header, names, point(t), point(t - shift))
                writer.write(conn, i * 5_000_000, store.serialize_cdr(msg, STATE_TYPE))
    return path


@pytest.mark.parametrize("mcap,legacy", [(True, False), (False, True)])
def test_controller_header_positions_and_raw_storage(tmp_path, mcap, legacy):
    a = write(tmp_path / "a", mcap=mcap, legacy=legacy)
    b = write(tmp_path / "b", mcap=mcap, legacy=legacy, shift=0.04)
    raw = next(b.glob("*.mcap" if mcap else "*.db3"))
    result = compare_replays(a, raw)
    assert result["before_topic"] == result["after_topic"] == TOPIC
    assert result["status"] == "exceeded"
    assert [r["axis"] for r in result["rows"]] == ["elbow", "wrist"]
    for row in result["rows"]:
        assert row["delay_ms"] == pytest.approx(40, abs=0.1)
        assert row["step_s"] == pytest.approx(0.02)


def test_multiple_controllers_require_explicit_selection(tmp_path):
    path = write(tmp_path / "a", topics=(TOPIC, "/second/controller_state"))
    with pytest.raises(ValueError, match="--topic"):
        compare_replays(path, path)
    with pytest.raises(ValueError, match="--topic"):
        compare_replays(path, path, topic="/different")
    assert (
        main(["diff", str(path), str(path), "--topic", TOPIC, "--out", str(tmp_path / "out")]) == 0
    )


@pytest.mark.parametrize("defect,reason", [("stamp", "increase"), ("order", "order changed")])
def test_bad_headers_or_reordered_joints(tmp_path, defect, reason):
    path = write(tmp_path / "bad", defect=defect)
    with pytest.raises(ValueError, match=reason):
        compare_replays(path, path)
