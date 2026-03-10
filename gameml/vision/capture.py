"""Screen capture using DXCam or BetterCam."""

import logging
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class ScreenCapture:
    """GPU-accelerated screen capture wrapper."""

    def __init__(self, target_fps: int = 30, region: Optional[tuple] = None):
        """
        Args:
            target_fps: Target capture FPS (30-60).
            region: Capture region (left, top, right, bottom) or None for full screen.
        """
        self.target_fps = target_fps
        self.region = region
        self._camera = None
        self._backend = None

    def start(self):
        """Initialize the capture device."""
        # Try dxcam first, then bettercam
        try:
            import dxcam
            self._camera = dxcam.create(output_color="BGR")
            self._backend = "dxcam"
            logger.info(f"Screen capture initialized with dxcam @ {self.target_fps} FPS")
        except ImportError:
            try:
                import bettercam
                self._camera = bettercam.create(output_color="BGR")
                self._backend = "bettercam"
                logger.info(f"Screen capture initialized with bettercam @ {self.target_fps} FPS")
            except ImportError:
                raise RuntimeError("Neither dxcam nor bettercam is installed")

        self._camera.start(
            target_fps=self.target_fps,
            region=self.region,
        )

    def grab_frame(self) -> Optional[np.ndarray]:
        """Grab a single frame. Returns BGR numpy array or None."""
        if self._camera is None:
            return None
        frame = self._camera.get_latest_frame()
        return frame

    def update_region(self, region: tuple):
        """Update the capture region (e.g. when window moves/resizes).

        Restarts the capture with the new region.
        """
        if region == self.region:
            return
        self.region = region
        if self._camera is not None:
            try:
                self._camera.stop()
            except Exception:
                pass
            self._camera.start(
                target_fps=self.target_fps,
                region=self.region,
            )
            logger.info(f"Capture region updated: {region}")

    def stop(self):
        """Stop capturing."""
        if self._camera is not None:
            try:
                self._camera.stop()
            except Exception:
                pass
            self._camera = None
            logger.info("Screen capture stopped")

    @property
    def backend(self) -> Optional[str]:
        return self._backend
