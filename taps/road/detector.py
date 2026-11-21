"""YOLO11 model loader with hardware accelerator selection."""

from __future__ import annotations

from pathlib import Path
from ultralytics import YOLO

WEIGHTS_DIR = Path("weights")


class ModelLoader:
    """Selects the available YOLO11 model format and inference device."""

    @staticmethod
    def load_best_model(
        weights_dir: Path = WEIGHTS_DIR,
    ) -> tuple[YOLO, int | str, str]:
        engine_path = weights_dir / "yolo11n.engine"
        pt_path = weights_dir / "yolo11n.pt"
        openvino_path = weights_dir / "yolo11n_openvino_model"
        onnx_path = weights_dir / "yolo11n.onnx"

        try:
            import torch

            if torch.cuda.is_available():
                if engine_path.exists():
                    return YOLO(str(engine_path)), 0, f"{engine_path.as_posix()} (TensorRT)"
                if pt_path.exists():
                    device_name = torch.cuda.get_device_name(0)
                    return YOLO(str(pt_path)), 0, f"{pt_path.as_posix()} (CUDA: {device_name})"
        except (ImportError, RuntimeError, OSError):
            pass

        if openvino_path.exists():
            try:
                import openvino as ov

                core = ov.Core()
                if "GPU" in core.available_devices:
                    return (
                        YOLO(str(openvino_path), task="detect"),
                        "intel:gpu",
                        f"{openvino_path.as_posix()} (Intel Iris Xe GPU)",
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
