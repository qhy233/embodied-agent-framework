"""Camera deprojection directly into the all-zero waist/leg frame."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from grasp.grasp_pipeline.common.body_zero_frame import (
    body_zero_to_waist_yaw,
    waist_yaw_to_body_zero,
)

from .deprojector import Deprojector

__all__ = ["BodyZeroDeprojector"]


class BodyZeroDeprojector:
    """Return targets in the frame where joints 31/32/51/52 are all zero.

    One robot-state snapshot is shared by arm forward kinematics and the body
    frame conversion.  The wrapped :class:`Deprojector` remains unchanged for
    existing callers.
    """

    def __init__(
        self,
        station: Any,
        calibration_path: str | Path,
        camera: Literal["head", "left", "right"],
    ) -> None:
        self._station = station
        self._deprojector = Deprojector(station, calibration_path, camera)
        self.image_size = self._deprojector.image_size

    @staticmethod
    def _body_joints(state: dict[str, Any]) -> tuple[Any, Any]:
        try:
            return state["waist_joints"], state["leg_joints"]
        except KeyError as exc:
            raise RuntimeError(
                f"机器人状态缺少零位转换所需字段：{exc.args[0]}"
            ) from exc

    def deproject(
        self,
        uv_depth_m: npt.ArrayLike,
        face_target: bool = True,
    ) -> npt.NDArray[np.float64]:
        """Return one ``xyz + xyzw`` pose in the all-zero body frame."""
        state = self._station.get_robot_state()
        pose_waist = self._deprojector.deproject(
            uv_depth_m,
            face_target=face_target,
            robot_state=state,
        )
        waist_joints, leg_joints = self._body_joints(state)
        return waist_yaw_to_body_zero(
            pose_waist,
            waist_joints,
            leg_joints,
        )

    def deproject_many(
        self,
        uv_depth_m: npt.ArrayLike,
        face_target: bool = True,
    ) -> npt.NDArray[np.float64]:
        """Return N ``xyz + xyzw`` poses using one robot-state snapshot."""
        state = self._station.get_robot_state()
        poses_waist = self._deprojector.deproject_many(
            uv_depth_m,
            face_target=face_target,
            robot_state=state,
        )
        if poses_waist.shape[0] == 0:
            return poses_waist.copy()
        waist_joints, leg_joints = self._body_joints(state)
        return np.vstack(
            [
                waist_yaw_to_body_zero(pose, waist_joints, leg_joints)
                for pose in poses_waist
            ]
        )

    def to_live_waist(
        self,
        pose_body_zero: npt.ArrayLike,
        *,
        robot_state: dict[str, Any] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Convert a zero-frame target to the current WAIST_YAW_LINK frame."""
        state = (
            self._station.get_robot_state()
            if robot_state is None
            else robot_state
        )
        waist_joints, leg_joints = self._body_joints(state)
        return body_zero_to_waist_yaw(
            pose_body_zero,
            waist_joints,
            leg_joints,
        )

    def from_live_waist(
        self,
        pose_waist_yaw: npt.ArrayLike,
        *,
        robot_state: dict[str, Any] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Convert a live WAIST_YAW_LINK target to the zero body frame."""
        state = (
            self._station.get_robot_state()
            if robot_state is None
            else robot_state
        )
        waist_joints, leg_joints = self._body_joints(state)
        return waist_yaw_to_body_zero(
            pose_waist_yaw,
            waist_joints,
            leg_joints,
        )
