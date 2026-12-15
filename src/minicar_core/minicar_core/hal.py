"""Hardware abstraction layer: what a drivetrain and a camera must provide.

ROS nodes talk only to these interfaces. The simulated backends (in
``minicar_bringup``) and the real ones implement the same methods, so the
rest of the stack does not know which one it is driving.

The real drivetrain backend is a **stub**: the car's motor-control code and
wire protocol are not in this repository. ``SerialDrivetrain`` documents the
exact contract the firmware must satisfy and raises until it is implemented.
See HARDWARE.md for the list of what is needed.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .camera import CameraModel


@dataclass
class WheelState:
    ticks_left: int  # cumulative, wraps handled by the backend
    ticks_right: int
    stamp: float  # seconds, monotonic clock of the host at receipt
    battery_v: float = float("nan")
    faults: list[str] = field(default_factory=list)


class DrivetrainBackend(ABC):
    """Contract:

    * ``set_wheel_velocities`` takes wheel angular velocities in rad/s,
      positive = the wheel turns so the car moves forward. The firmware must
      stop the motors by itself if it receives no command for 0.5 s.
    * ``read_state`` returns cumulative encoder ticks, positive forward, and
      must be callable at >= 50 Hz.
    * ``stop`` commands zero immediately; it must be safe to call repeatedly.
    """

    @abstractmethod
    def set_wheel_velocities(self, left_rad_s: float, right_rad_s: float) -> None: ...

    @abstractmethod
    def read_state(self) -> WheelState | None: ...

    @abstractmethod
    def stop(self) -> None: ...

    def close(self) -> None:
        self.stop()


class CameraBackend(ABC):
    @abstractmethod
    def read(self) -> tuple[np.ndarray, float] | None:
        """Return (BGR or grayscale uint8 image, capture stamp in seconds) or None."""

    @abstractmethod
    def camera_model(self) -> CameraModel: ...

    def close(self) -> None:
        pass


class NotConfiguredError(RuntimeError):
    pass


class SerialDrivetrain(DrivetrainBackend):
    """Stub for the car's hoverboard-motor PCB.

    To finish it, provide (see HARDWARE.md):
      1. the existing drivetrain code, or the protocol: framing, byte order,
         checksum, baud rate, command units (rad/s, RPM, PWM?), feedback
         message (ticks? speed?) and rate;
      2. the wheel direction conventions and encoder counts per revolution;
      3. the firmware's own command timeout and fault flags.
    Then implement ``_encode_command`` / ``_decode_feedback`` below.
    """

    def __init__(self, port: str = "/dev/ttyUSB0", baud: int = 115200, **_):
        self.port = port
        self.baud = baud
        raise NotConfiguredError(
            "SerialDrivetrain is a stub: the drivetrain protocol is not in this repository. "
            "See HARDWARE.md ('What I need from you') and minicar_core/hal.py."
        )

    def _encode_command(self, left_rad_s: float, right_rad_s: float) -> bytes:  # pragma: no cover
        raise NotImplementedError

    def _decode_feedback(self, data: bytes) -> WheelState | None:  # pragma: no cover
        raise NotImplementedError

    def set_wheel_velocities(self, left_rad_s, right_rad_s):  # pragma: no cover
        raise NotImplementedError

    def read_state(self):  # pragma: no cover
        raise NotImplementedError

    def stop(self):  # pragma: no cover
        raise NotImplementedError


class V4L2Camera(CameraBackend):
    """A UVC/V4L2 camera through OpenCV. Intrinsics come from the calibration file."""

    def __init__(self, device: str | int, model: CameraModel, fps: float = 30.0):
        import cv2

        self._cv2 = cv2
        self.model = model
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2) if isinstance(device, str) else cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, model.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, model.height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {device}")

    def read(self):
        ok, img = self.cap.read()
        if not ok:
            return None
        if img.shape[1] != self.model.width or img.shape[0] != self.model.height:
            raise RuntimeError(
                f"camera gives {img.shape[1]}x{img.shape[0]}, calibration is {self.model.width}x{self.model.height}"
            )
        return img, time.monotonic()

    def camera_model(self):
        return self.model

    def close(self):
        self.cap.release()
