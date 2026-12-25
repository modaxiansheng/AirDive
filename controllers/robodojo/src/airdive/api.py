"""Small shared boundary for simulator and policy processes. All distances in m."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Camera:
    rgb: np.ndarray  # H,W,3 uint8, top-left origin
    depth: np.ndarray  # H,W optical-axis depth, NaN or 0 invalid
    K: np.ndarray  # 3x3 intrinsics
    T: np.ndarray  # 4x4 camera (OpenCV) to world


@dataclass
class Arm:
    xyz: np.ndarray  # (3,) gripper pinch point in simulator world, z up
    opening: float  # normalized, 1 open, 0 closed


@dataclass
class Observation:
    instruction: str
    camera: Camera  # main view
    arms: dict[str, Arm]  # "right" for single arm, otherwise "left" and "right"
    table_z: float  # calibrated support height in same world frame


@dataclass
class Target:
    arm: str
    xyz: np.ndarray  # absolute pinch point in same world frame
    opening: float  # 0 or 1
    yaw: float = 0.0  # radians relative to neutral downward attitude


class Environment(Protocol):
    max_steps: int  # native budget
    steps: int  # executed native steps
    def reset(self) -> Observation: ...
    def observe(self) -> Observation: ...
    def proprio(self) -> dict[str, Arm]: ...
    def step(self, target: Target) -> bool:
        """Bounded control toward target. True on termination (including timeout)."""
        ...
    def result(self) -> dict:
        """Must contain success: bool; may include score and metadata."""
        ...
    def close(self) -> None: ...
