import argparse
from pathlib import Path
from typing import Iterable, List

import cv2
import numpy as np
import torch
from torchvision import transforms

from model.load_param_data import load_param
from model.model_DNANet import DNANet, Res_CBAM_block


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"}


class DNANetInferWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        return out


def parse_args():
    parser = argparse.ArgumentParser(description="Run DNANet on videos and export binary mask videos.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="dataset/MY-DATA/红外目标片段",
        help="Input video directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="result/MY-DATA-binary-videos",
        help="Output root directory.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        default=[
            "weights/NUDT-SIRST_DNANet-ResNet-18.pth",
            "weights/NUAA-SIRST_DNANet-ResNet-18.pth",
            "weights/NUST-SIRST_DNANet-ResNet-18.pth",
            "weights/pretrain_DNANet_model.tar",
        ],
        help="Checkpoint paths.",
    )
    parser.add_argument("--base_size", type=int, default=256, help="Model input size.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Binary threshold on model logits (repo default is 0.0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="torch",
        choices=["torch", "trt"],
        help="Inference backend: torch or TensorRT(torch2trt).",
    )
    parser.add_argument(
        "--trt_cache_dir",
        type=str,
        default="weights/trt_engines",
        help="TensorRT engine cache directory (torch2trt state_dict).",
    )
    parser.add_argument(
        "--trt_fp16",
        action="store_true",
        help="Enable fp16 mode for TensorRT build.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process first N videos for debug. 0 means all videos.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output videos.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested cuda, but torch.cuda.is_available() is False.")
        return torch.device("cuda:0")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def list_videos(input_dir: Path) -> List[Path]:
    videos = [p for p in sorted(input_dir.iterdir()) if p.is_file() and p.suffix in VIDEO_EXTS]
    return videos


def load_model(weight_path: Path, device: torch.device) -> torch.nn.Module:
    nb_filter, num_blocks = load_param("three", "resnet_18")
    model = DNANet(
        num_classes=1,
        input_channels=3,
        block=Res_CBAM_block,
        num_blocks=num_blocks,
        nb_filter=nb_filter,
        deep_supervision="True",
    )

    # WARNING: weights_only=False can execute arbitrary pickle code. Use trusted checkpoints only.
    ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()
    return model


def build_or_load_trt_model(
    wrapped_model: torch.nn.Module,
    device: torch.device,
    base_size: int,
    model_tag: str,
    cache_dir: Path,
    fp16: bool,
) -> torch.nn.Module:
    if device.type != "cuda":
        raise RuntimeError("TensorRT backend requires CUDA device.")
    try:
        from torch2trt import TRTModule, torch2trt
    except Exception as e:
        raise RuntimeError(f"Failed to import torch2trt: {e}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    engine_name = f"{model_tag}_bs1_{base_size}_fp16{int(fp16)}.pth"
    engine_path = cache_dir / engine_name

    if engine_path.exists():
        print(f"[INFO] loading TRT engine cache: {engine_path}")
        trt_model = TRTModule()
        trt_model.load_state_dict(torch.load(str(engine_path), map_location=device, weights_only=False))
        trt_model = trt_model.to(device)
        trt_model.eval()
        return trt_model

    print(f"[INFO] building TRT engine: {engine_path}")
    dummy = torch.zeros((1, 3, base_size, base_size), device=device)
    try:
        with torch.no_grad():
            trt_model = torch2trt(
                wrapped_model,
                [dummy],
                fp16_mode=fp16,
                max_batch_size=1,
            )
    except Exception as e:
        raise RuntimeError(
            "TensorRT engine build failed. "
            "Please verify TensorRT/CUDA runtime compatibility on this host "
            "(e.g. `import tensorrt as trt; trt.Builder(...)` should succeed). "
            f"Original error: {e}"
        )
    torch.save(trt_model.state_dict(), str(engine_path))
    print(f"[INFO] TRT engine saved: {engine_path}")
    trt_model.eval()
    return trt_model


def frame_to_tensor(frame_bgr: np.ndarray, base_size: int, normalize: transforms.Normalize) -> torch.Tensor:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (base_size, base_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float() / 255.0
    tensor = normalize(tensor)
    return tensor.unsqueeze(0)


def infer_video(
    model: torch.nn.Module,
    video_path: Path,
    output_path: Path,
    device: torch.device,
    base_size: int,
    threshold: float,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
        isColor=False,
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open writer for: {output_path}")

    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            inp = frame_to_tensor(frame, base_size, normalize).to(device)

            pred = model(inp)

            pred_np = pred.squeeze().detach().cpu().numpy()
            mask_small = (pred_np > threshold).astype(np.uint8) * 255
            mask_full = cv2.resize(mask_small, (width, height), interpolation=cv2.INTER_NEAREST)
            writer.write(mask_full)

    cap.release()
    writer.release()


def iter_weight_paths(weight_args: Iterable[str]) -> List[Path]:
    paths = [Path(p) for p in weight_args]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing weight files:\n" + "\n".join(missing))
    return paths


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    weight_paths = iter_weight_paths(args.weights)
    videos = list_videos(input_dir)
    if args.limit > 0:
        videos = videos[: args.limit]
    if not videos:
        raise RuntimeError(f"No videos found in {input_dir}")

    device = resolve_device(args.device)
    if args.backend == "trt" and device.type != "cuda":
        raise RuntimeError("backend=trt requires CUDA. Please set --device cuda and ensure GPU is available.")
    print(f"[INFO] device={device}, backend={args.backend}, videos={len(videos)}, weights={len(weight_paths)}")

    for w_idx, weight_path in enumerate(weight_paths, start=1):
        model_tag = weight_path.stem
        model_out_dir = output_root / model_tag
        model_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[INFO] ({w_idx}/{len(weight_paths)}) loading weight: {weight_path}")
        base_model = load_model(weight_path, device)
        wrapped_model = DNANetInferWrapper(base_model).to(device).eval()
        if args.backend == "trt":
            model = build_or_load_trt_model(
                wrapped_model=wrapped_model,
                device=device,
                base_size=args.base_size,
                model_tag=model_tag,
                cache_dir=Path(args.trt_cache_dir),
                fp16=args.trt_fp16,
            )
        else:
            model = wrapped_model

        for v_idx, video_path in enumerate(videos, start=1):
            out_name = video_path.stem + "_binary.mp4"
            out_path = model_out_dir / out_name
            if out_path.exists() and (not args.overwrite):
                print(f"[SKIP] ({v_idx}/{len(videos)}) {out_path}")
                continue

            print(f"[RUN ] ({v_idx}/{len(videos)}) {video_path.name}")
            infer_video(
                model=model,
                video_path=video_path,
                output_path=out_path,
                device=device,
                base_size=args.base_size,
                threshold=args.threshold,
            )

        del model
        del wrapped_model
        del base_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[DONE] Binary videos saved to: {output_root}")


if __name__ == "__main__":
    main()
