"""YOLO11 model loader with cross-platform hardware accelerator selection."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from ultralytics import YOLO

WEIGHTS_DIR = Path("weights")


class ModelLoader:
    """Selects the available YOLO11 model format and inference device."""

    @staticmethod
    def is_hardware_accelerated(target_device: int | str, model_desc: str = "") -> bool:
        """Returns True when the selected backend runs on a GPU or Neural Engine."""
        if target_device in (0, "mps", "intel:gpu"):
            return True
        return "CoreML" in model_desc

    @staticmethod
    def _is_mps_available(torch_module: Any) -> bool:
        backends = getattr(torch_module, "backends", None)
        mps = getattr(backends, "mps", None)
        return bool(mps is not None and mps.is_available())

    @staticmethod
    def load_best_model(
        weights_dir: Path = WEIGHTS_DIR,
    ) -> tuple[YOLO, int | str, str]:
        engine_path = weights_dir / "yolo11n.engine"
        coreml_path = weights_dir / "yolo11n.mlpackage"
        pt_path = weights_dir / "yolo11n.pt"
        openvino_path = weights_dir / "yolo11n_openvino_model"
        onnx_path = weights_dir / "yolo11n.onnx"

        torch_module: Any = None
        try:
            import torch

            torch_module = torch
            if torch.cuda.is_available():
                if engine_path.exists():
                    return YOLO(str(engine_path)), 0, f"{engine_path.as_posix()} (TensorRT)"
                if pt_path.exists():
                    device_name = torch.cuda.get_device_name(0)
                    return YOLO(str(pt_path)), 0, f"{pt_path.as_posix()} (CUDA: {device_name})"
        except (ImportError, RuntimeError, OSError):
            pass

        if sys.platform == "darwin" and coreml_path.exists():
            try:
                import coremltools  # noqa: F401

                return (
                    YOLO(str(coreml_path), task="detect"),
                    "cpu",
                    f"{coreml_path.as_posix()} (CoreML / Apple Neural Engine)",
                )
            except (ImportError, RuntimeError, OSError):
                pass

        if torch_module is not None and pt_path.exists():
            try:
                if ModelLoader._is_mps_available(torch_module):
                    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
                    return YOLO(str(pt_path)), "mps", f"{pt_path.as_posix()} (Apple MPS)"
            except (RuntimeError, OSError):
                pass

        if openvino_path.exists():
            try:
                import openvino as ov

                core = ov.Core()
                if "GPU" in core.available_devices:
                    return (
                        YOLO(str(openvino_path), task="detect"),
                        "intel:gpu",
                        f"{openvino_path.as_posix()} (Intel GPU / OpenVINO)",
                    )
                return (
                    YOLO(str(openvino_path), task="detect"),
                    "intel:cpu",
                    f"{openvino_path.as_posix()} (OpenVINO CPU)",
                )
            except (ImportError, RuntimeError, OSError):
                return (
                    YOLO(str(openvino_path), task="detect"),
                    "intel:cpu",
                    f"{openvino_path.as_posix()} (OpenVINO CPU)",
                )

        if onnx_path.exists():
            return YOLO(str(onnx_path)), "cpu", f"{onnx_path.as_posix()} (ONNXRuntime CPU)"

        return YOLO(str(pt_path)), "cpu", f"{pt_path.as_posix()} (PyTorch CPU)"
