import argparse
import time
from pathlib import Path
from typing import List

import cv2
import torch
from torchvision import transforms

from infer_videos_binary import (
    DNANetInferWrapper,
    build_or_load_trt_model,
    frame_to_tensor,
    list_videos,
    load_model,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="TensorRT batch inference for videos with binary output and FPS/progress logs."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="dataset/MY-DATA/红外目标片段",
        help="输入视频目录",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="result/MY-DATA-binary-videos-trt",
        help="输出目录（按模型名分子目录）",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        default=[
            "weights/NUDT-SIRST_DNANet-ResNet-18.pth",
            "weights/NUAA-SIRST_DNANet-ResNet-18.pth",
            "weights/NUST-SIRST_DNANet-ResNet-18.pth",
        ],
        help="模型权重路径列表",
    )
    parser.add_argument("--base_size", type=int, default=256, help="模型输入分辨率")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="二值化阈值（pred > threshold）",
    )
    parser.add_argument(
        "--engine_cache_dir",
        type=str,
        default="weights/trt_engines",
        help="TensorRT 引擎缓存目录",
    )
    parser.add_argument(
        "--trt_fp16",
        action="store_true",
        help="使用 FP16 构建 TensorRT 引擎",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在输出视频",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="仅处理前 N 个视频；0 表示处理全部",
    )
    parser.add_argument(
        "--print_every",
        type=int,
        default=25,
        help="每多少帧打印一次当前视频进度与实时 FPS",
    )
    return parser.parse_args()


def _assert_paths(paths: List[Path], name: str):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{name} 不存在:\n" + "\n".join(missing))


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，无法使用 TensorRT。")

    input_dir = Path(args.input_dir)
    output_root = Path(args.output_dir)
    cache_dir = Path(args.engine_cache_dir)
    weight_paths = [Path(p) for p in args.weights]

    _assert_paths([input_dir], "输入目录")
    _assert_paths(weight_paths, "权重文件")

    videos = list_videos(input_dir)
    if args.limit > 0:
        videos = videos[: args.limit]
    if not videos:
        raise RuntimeError(f"未在目录中发现视频: {input_dir}")

    device = torch.device("cuda:0")
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    output_root.mkdir(parents=True, exist_ok=True)

    total_jobs = len(weight_paths) * len(videos)
    done_jobs = 0
    global_frames = 0
    global_time = 0.0
    t_global0 = time.perf_counter()

    print(
        f"[START] device={device}, videos={len(videos)}, weights={len(weight_paths)}, total_jobs={total_jobs}"
    )

    for w_idx, weight_path in enumerate(weight_paths, start=1):
        model_tag = weight_path.stem
        model_out_dir = output_root / model_tag
        model_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[MODEL] ({w_idx}/{len(weight_paths)}) {weight_path}")
        base_model = load_model(weight_path, device)
        wrapped = DNANetInferWrapper(base_model).to(device).eval()
        trt_model = build_or_load_trt_model(
            wrapped_model=wrapped,
            device=device,
            base_size=args.base_size,
            model_tag=model_tag,
            cache_dir=cache_dir,
            fp16=args.trt_fp16,
        )
        trt_model.eval()

        for v_idx, video_path in enumerate(videos, start=1):
            done_jobs += 1
            out_path = model_out_dir / f"{video_path.stem}_binary.mp4"
            if out_path.exists() and not args.overwrite:
                print(f"[SKIP] job={done_jobs}/{total_jobs} video={video_path.name}")
                continue

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"[FAIL] 无法打开视频: {video_path}")
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
                isColor=False,
            )
            if not writer.isOpened():
                cap.release()
                print(f"[FAIL] 无法写出视频: {out_path}")
                continue

            print(
                f"[RUN ] job={done_jobs}/{total_jobs} ({v_idx}/{len(videos)}) "
                f"{video_path.name} frames={frame_total}"
            )

            n = 0
            t0 = time.perf_counter()
            with torch.no_grad():
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    inp = frame_to_tensor(frame, args.base_size, normalize).to(device)
                    pred = trt_model(inp)
                    mask = (pred.squeeze().detach().cpu().numpy() > args.threshold).astype("uint8") * 255
                    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                    writer.write(mask)
                    n += 1

                    if args.print_every > 0 and (n % args.print_every == 0):
                        torch.cuda.synchronize()
                        t_now = time.perf_counter()
                        cur_fps = n / max(t_now - t0, 1e-9)
                        pct = (n / frame_total * 100.0) if frame_total > 0 else 0.0
                        print(
                            f"       frame={n}/{frame_total} ({pct:.1f}%) "
                            f"cur_fps={cur_fps:.2f}"
                        )
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            cap.release()
            writer.release()

            elapsed = max(t1 - t0, 1e-9)
            avg_fps = n / elapsed if n > 0 else 0.0
            global_frames += n
            global_time += elapsed
            global_avg_fps = global_frames / max(global_time, 1e-9)

            print(
                f"[DONE] {video_path.name} frames={n} "
                f"video_avg_fps={avg_fps:.2f} global_avg_fps={global_avg_fps:.2f}"
            )

        del trt_model, wrapped, base_model
        torch.cuda.empty_cache()

    t_global1 = time.perf_counter()
    print(
        f"\n[ALL DONE] elapsed={t_global1 - t_global0:.1f}s "
        f"global_avg_fps={global_frames / max(global_time, 1e-9):.2f}"
    )


if __name__ == "__main__":
    main()
