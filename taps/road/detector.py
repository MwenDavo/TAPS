"""YOLO11 model loader with hardware accelerator selection."""

from __future__ import annotations

from pathlib import Path
from ultralytics import YOLO


class ModelLoader:
    """Selects the available YOLO11 model format and inference device."""

    @staticmethod
    def load_best_model() -> tuple[YOLO, int | str, str]:
        try:
            import torch

            if torch.cuda.is_available():
                if Path("yolo11n.engine").exists():
                    return YOLO("yolo11n.engine"), 0, "yolo11n.engine (TensorRT)"
                if Path("yolo11n.pt").exists():
                    device_name = torch.cuda.get_device_name(0)
                    return YOLO("yolo11n.pt"), 0, f"yolo11n.pt (CUDA: {device_name})"
        except (ImportError, RuntimeError, OSError):
            pass

        if Path("yolo11n_openvino_model").exists():
            try:
                import openvino as ov

                core = ov.Core()
                if "GPU" in core.available_devices:
                    return (
                        YOLO("yolo11n_openvino_model", task="detect"),
                        "intel:gpu",
                        "yolo11n_openvino_model (Intel Iris Xe GPU)",
                    )
                return (
                    YOLO("yolo11n_openvino_model", task="detect"),
                    "intel:cpu",
                    "yolo11n_openvino_model (OpenVINO CPU)",
                )
            except (ImportError, RuntimeError, OSError):
                return (
                    YOLO("yolo11n_openvino_model", task="detect"),
                    "intel:cpu",
                    "yolo11n_openvino_model (OpenVINO CPU)",
                )

        if Path("yolo11n.onnx").exists():
            return YOLO("yolo11n.onnx"), "cpu", "yolo11n.onnx (ONNXRuntime CPU)"

        return YOLO("yolo11n.pt"), "cpu", "yolo11n.pt (PyTorch CPU)"
