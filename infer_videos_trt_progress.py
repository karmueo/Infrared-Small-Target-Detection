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


def parse_roi(roi_text: str):
    if not roi_text:
        return None
    parts = [p.strip() for p in roi_text.split(",")]
    if len(parts) != 4:
        raise ValueError("--ignore_roi 格式错误，应为 x1,y1,x2,y2")
    x1, y1, x2, y2 = [int(v) for v in parts]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("--ignore_roi 坐标错误，需满足 x2>x1 且 y2>y1")
    return (x1, y1, x2, y2)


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
        help="输出目录（mask/split 模式按模型分子目录；quad 模式直接输出四分屏视频）",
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
        "--ignore_roi",
        type=str,
        default="",
        help="屏蔽检测 ROI，格式 x1,y1,x2,y2；例如 0,0,160,20",
    )
    parser.add_argument(
        "--output_mode",
        type=str,
        default="mask",
        choices=["mask", "split", "quad"],
        help="输出模式：mask=仅二值化视频；split=左右分屏（左原视频，右二值视频）；quad=四分屏（左上原视频，其余3屏为3个模型二值化）",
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
        default=0,
        help="保留参数兼容；默认关闭单视频帧级进度打印（设为0表示不打印）",
    )
    return parser.parse_args()


def _assert_paths(paths: List[Path], name: str):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{name} 不存在:\n" + "\n".join(missing))


def draw_model_label(mask_bgr, label: str):
    text = label
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    margin = 6
    x = max(margin, mask_bgr.shape[1] - tw - margin)
    y = max(th + margin, margin)
    # 先画深色底，保证白色字在亮背景上可读
    cv2.rectangle(
        mask_bgr,
        (x - 4, y - th - 4),
        (x + tw + 4, y + 4),
        (0, 0, 0),
        -1,
    )
    cv2.putText(mask_bgr, text, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return mask_bgr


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
    ignore_roi = parse_roi(args.ignore_roi)
    output_root.mkdir(parents=True, exist_ok=True)

    global_frames = 0
    global_time = 0.0
    t_global0 = time.perf_counter()
    total_videos = len(videos)
    done_videos = 0

    if args.output_mode == "quad":
        if len(weight_paths) < 3:
            raise ValueError("output_mode=quad 需要至少 3 个权重路径（--weights）。")
        if len(weight_paths) > 3:
            print(f"[WARN] output_mode=quad 仅使用前3个模型，已忽略其余 {len(weight_paths) - 3} 个。")
            weight_paths = weight_paths[:3]

        print(
            f"[START] device={device}, videos={total_videos}, weights=3, mode=quad"
        )
        if ignore_roi is not None:
            print(f"[START] ignore_roi={ignore_roi}")

        trt_models = []
        model_tags = []
        for idx, weight_path in enumerate(weight_paths, start=1):
            model_tag = weight_path.stem
            print(f"[MODEL] ({idx}/3) {weight_path}")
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
            trt_models.append(trt_model)
            model_tags.append(model_tag)

        for v_idx, video_path in enumerate(videos, start=1):
            out_path = output_root / f"{video_path.stem}_quad.mp4"
            video_pct_before = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
            print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_before:.2f}%)")

            if out_path.exists() and not args.overwrite:
                done_videos += 1
                print(f"[SKIP] ({v_idx}/{total_videos}) {video_path.name}")
                video_pct_after = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
                print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_after:.2f}%)")
                continue

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                done_videos += 1
                print(f"[FAIL] 无法打开视频: {video_path}")
                video_pct_after = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
                print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_after:.2f}%)")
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
                (width * 2, height * 2),
                isColor=True,
            )
            if not writer.isOpened():
                cap.release()
                done_videos += 1
                print(f"[FAIL] 无法写出视频: {out_path}")
                video_pct_after = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
                print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_after:.2f}%)")
                continue

            print(f"[RUN ] ({v_idx}/{total_videos}) {video_path.name} frames={frame_total}")
            n = 0
            t0 = time.perf_counter()
            with torch.no_grad():
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    inp = frame_to_tensor(frame, args.base_size, normalize).to(device)
                    model_masks = []
                    for m_idx, trt_model in enumerate(trt_models):
                        pred = trt_model(inp)
                        mask = (pred.squeeze().detach().cpu().numpy() > args.threshold).astype("uint8") * 255
                        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                        if ignore_roi is not None:
                            x1, y1, x2, y2 = ignore_roi
                            x1 = max(0, min(x1, width))
                            x2 = max(0, min(x2, width))
                            y1 = max(0, min(y1, height))
                            y2 = max(0, min(y2, height))
                            if x2 > x1 and y2 > y1:
                                mask[y1:y2, x1:x2] = 0
                        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                        mask_bgr = draw_model_label(mask_bgr, model_tags[m_idx])
                        model_masks.append(mask_bgr)

                    top = cv2.hconcat([frame, model_masks[0]])
                    bottom = cv2.hconcat([model_masks[1], model_masks[2]])
                    quad = cv2.vconcat([top, bottom])
                    writer.write(quad)
                    n += 1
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
            done_videos += 1
            video_pct_after = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
            print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_after:.2f}%)")

        del trt_models
        torch.cuda.empty_cache()
    else:
        total_jobs = len(weight_paths) * len(videos)
        done_jobs = 0
        print(
            f"[START] device={device}, videos={len(videos)}, weights={len(weight_paths)}, total_jobs={total_jobs}"
        )
        if ignore_roi is not None:
            print(f"[START] ignore_roi={ignore_roi}")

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
                video_pct_before = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
                print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_before:.2f}%)")
                if out_path.exists() and not args.overwrite:
                    print(f"[SKIP] job={done_jobs}/{total_jobs} video={video_path.name}")
                    done_videos += 1
                    video_pct_after = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
                    print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_after:.2f}%)")
                    continue

                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    print(f"[FAIL] 无法打开视频: {video_path}")
                    done_videos += 1
                    video_pct_after = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
                    print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_after:.2f}%)")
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
                    (width * 2, height) if args.output_mode == "split" else (width, height),
                    isColor=True if args.output_mode == "split" else False,
                )
                if not writer.isOpened():
                    cap.release()
                    print(f"[FAIL] 无法写出视频: {out_path}")
                    done_videos += 1
                    video_pct_after = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
                    print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_after:.2f}%)")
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
                        if ignore_roi is not None:
                            x1, y1, x2, y2 = ignore_roi
                            x1 = max(0, min(x1, width))
                            x2 = max(0, min(x2, width))
                            y1 = max(0, min(y1, height))
                            y2 = max(0, min(y2, height))
                            if x2 > x1 and y2 > y1:
                                mask[y1:y2, x1:x2] = 0
                        if args.output_mode == "split":
                            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                            split_frame = cv2.hconcat([frame, mask_bgr])
                            writer.write(split_frame)
                        else:
                            writer.write(mask)
                        n += 1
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
                done_videos += 1
                video_pct_after = (done_videos / total_videos * 100.0) if total_videos > 0 else 0.0
                print(f"[VIDEO PROGRESS] done={done_videos}/{total_videos} ({video_pct_after:.2f}%)")

            del trt_model, wrapped, base_model
            torch.cuda.empty_cache()

    t_global1 = time.perf_counter()
    print(
        f"\n[ALL DONE] elapsed={t_global1 - t_global0:.1f}s "
        f"global_avg_fps={global_frames / max(global_time, 1e-9):.2f}"
    )


if __name__ == "__main__":
    main()
