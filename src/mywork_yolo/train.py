"""Train the eight-class TarkiZ detector on V1 (default) or pretrained V3."""
import argparse
import hashlib
import os
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"

import torch
from ultralytics import YOLO

if __package__:
    from .training_monitor import TrainingMonitor, TrainingPaused
else:
    from training_monitor import TrainingMonitor, TrainingPaused

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset" / "balanced" / "max.yaml"
EXPERIMENTS = ROOT / "experiments"


RUN_NAME = "tarkiz_v1_light_aug"


def latest_run(name=RUN_NAME):
    runs = [p for p in EXPERIMENTS.glob(name + "*") if (p / "args.yaml").is_file()]
    return max(runs, key=lambda p: (p / "args.yaml").stat().st_mtime, default=None)


def checkpoint(run):
    """Read only our local training run. Refuse Ultralytics' fallback to fresh training."""
    last = run / "weights" / "last.pt"
    if not last.is_file():
        print(f"{run.name}: no completed epoch saved yet.")
        return None
    model = YOLO(str(last))
    state = model.ckpt
    total = int(state["train_args"]["epochs"])
    completed = state["epoch"] + 1
    if completed <= 0 or state.get("optimizer") is None:
        history = (state.get("train_results") or {}).get("epoch", [])
        if history:
            saved = int(history[-1])
            print(f"{run.name}: {saved}/{total} epochs completed, training finished.")
        print("Finalized weights, no resumable optimizer state.")
        return None
    print(f"{run.name}: {completed}/{total} epochs saved, {total - completed} remaining.")
    if completed >= total:
        return None
    print(f"Next epoch: {completed + 1}. Checkpoint: {last}")
    return model


def main():
    try:
        run_training()
    except TrainingPaused as pause:
        print(pause, flush=True)


def run_training():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Write live.html without opening it")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--expanded", action="store_true", help="Weighted V3 with extra classroom training frames")
    versions.add_argument("--v3-weighted", action="store_true", help="Pretrained V3 with moderate inverse-frequency class weights")
    versions.add_argument("--v3", action="store_true", help="Use the separate V3 dataset and pretrained run")
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--resume", action="store_true", help="Continue the latest TarkiZ run")
    commands.add_argument("--pause", action="store_true", help="Pause after the next checkpoint")
    commands.add_argument("--status", action="store_true", help="Show saved and remaining epochs")
    args = parser.parse_args()
    name = "tarkiz_v3_pretrained" if args.v3 else RUN_NAME
    if args.v3_weighted:
        args.v3 = True
        name = "tarkiz_v3_weighted"
    dataset = ROOT / "dataset/v3/data.yaml" if args.v3 else DATASET
    if args.expanded:
        args.v3 = args.v3_weighted = True
        dataset = ROOT / "dataset/expanded/data.yaml"
        name = "tarkiz_expanded"
    run = latest_run(name)
    if args.resume or args.status or args.pause:
        if run is None:
            print("No matching run found. Start training first.")
            return
        if args.pause:
            (run / "pause.request").touch()
            print(f"Pause requested for {run.name}. Wait for the training terminal to confirm.")
            return
        model = checkpoint(run)
        if args.status or model is None:
            return
    elif args.v3:
        weights = ROOT / "models/yolo11n.pt"
        if not dataset.is_file():
            raise FileNotFoundError(dataset)
        expected = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected YOLO11n weights. Check the official v8.4.0 release.")
        model = YOLO(str(weights))
    else:
        model = YOLO("yolo11n.yaml")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    print("GPU:", torch.cuda.get_device_name(0))

    monitor = TrainingMonitor(open_browser=not args.no_browser)
    for event in ("on_train_start", "on_train_epoch_start", "on_train_batch_end",
                  "on_model_save", "on_train_end"):
        model.add_callback(event, getattr(monitor, event))

    if args.resume:
        (run / "pause.request").unlink(missing_ok=True)
        model.train(resume=True, data=str(dataset), device=0, save_dir=str(run))
        return

    model.train(
        data=str(dataset),
        epochs=100,
        patience=20 if args.v3 else 0,
        imgsz=640,
        batch=4 if args.v3 else 2,
        pretrained=args.v3,
        cls_pw=0.35 if args.v3_weighted else 0.0,
        device=0,
        workers=2,
        cache=False,
        amp=not args.v3,
        optimizer="auto",
        seed=42,
        deterministic=True,

        # Light color and geometric changes for classroom images.
        hsv_h=0.01,
        hsv_s=0.25,
        hsv_v=0.30,
        degrees=5.0,
        translate=0.05,
        scale=0.15,
        fliplr=0.5,
        flipud=0.0,
        shear=0.0,
        perspective=0.0,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        close_mosaic=0,

        project=str(EXPERIMENTS),
        name=name,
        exist_ok=False,
        val=True,
        save=True,  # Ultralytics updates last.pt and best.pt after validation.
        save_period=-1,  # The monitor uses completed epochs for the 10-epoch saves.
        plots=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()

