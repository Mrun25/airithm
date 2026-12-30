"""Command line entry points."""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

from . import dataset, simulate
from .expr import ExpressionError, format_number, solve, tokens_from_labels
from .model import GlyphModel
from .pipeline import Engine
from .render import answer_card, compose
from .segments import group_strokes
from .tracking import DEFAULT_MODEL, MODEL_URL, HandTracker, ScriptedSource, VideoSource

WIDTH, HEIGHT = 1280, 720


# ------------------------------------------------------------------ helpers
def _download(url: str, path: str) -> None:
    import urllib.request
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path):
        print(f"already have {path}")
        return
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, path)
    print(f"wrote {path}")


def cmd_download_data(args) -> None:
    base = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    for name in dataset.FILES.values():
        _download(base + name, os.path.join(args.mnist_dir, name))
    _download(MODEL_URL, DEFAULT_MODEL)


def cmd_train(args) -> None:
    from . import train as trainer
    trainer.main(args.mnist_dir, n_mnist=args.n_mnist, n_aug=args.n_aug,
                 n_air=args.n_air, n_ops=args.n_ops)


def cmd_eval(args) -> None:
    from .evaluate import main as run_eval
    run_eval(args.cases, args.out)


def _load_model(path: str) -> GlyphModel:
    return GlyphModel.load(path)


def _speaker(enabled: bool):
    if not enabled:
        return lambda text: None
    import shutil
    import subprocess

    def speak(text: str) -> None:
        for cmd in (["espeak", text], ["say", text], ["spd-say", text]):
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except OSError:
                    continue
    return speak


# ---------------------------------------------------------------------- run
def cmd_run(args) -> None:
    model = _load_model(args.model)
    if args.source == "video":
        source = VideoSource(args.input, gesture=args.gesture, model_path=args.hand_model,
                             stride=args.stride)
    elif args.source == "webcam":
        source = VideoSource(int(args.input or 0), gesture=args.gesture,
                             model_path=args.hand_model, stride=args.stride)
    else:
        raise SystemExit("run supports --source webcam or --source video")

    engine = Engine(model, WIDTH, HEIGHT, confidence_threshold=args.confidence)
    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 30, (WIDTH, HEIGHT))
    speak = _speaker(args.speak)
    spoken = set()
    frames = 0
    state = engine.state
    for frame, sample in source:
        if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
            frame = cv2.resize(frame, (WIDTH, HEIGHT))
        state = engine.step(frame, sample)
        shown = compose(frame, engine, state, sample, footer=f"{args.source} | gesture: {args.gesture}")
        if state.answer and state.answer not in spoken:
            spoken.add(state.answer)
            speak(f"{state.expression} equals {state.answer}")
        if writer is not None:
            writer.write(shown)
        frames += 1
        if args.output_frames and frames % 30 == 0:
            cv2.imwrite(os.path.join(args.output_frames, f"frame_{frames:05d}.png"), shown)
        if args.show:
            cv2.imshow("airmath", shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                engine.reset()
            if key == ord("e"):
                state = engine.evaluate_now()
    source.close()
    if writer is not None:
        writer.release()
        print(f"wrote {args.output}")
    if args.final_frame:
        cv2.imwrite(args.final_frame, compose(frame, engine, state, sample, footer=args.source))
        print(f"wrote {args.final_frame}")
    print(json.dumps({"frames": frames, "expression": state.expression, "answer": state.answer,
                      "error": state.error, "warning": state.warning,
                      "symbols": [{"label": s.label, "confidence": round(s.confidence, 3)}
                                  for s in state.symbols]}, indent=2))


# --------------------------------------------------------------------- demo
def cmd_demo(args) -> None:
    from .handvideo import build
    tokens = list(args.equation)
    rng = np.random.default_rng(args.seed)
    pool = None
    if not args.font_only:
        try:
            _, _, Xte, yte = dataset.load_mnist(args.mnist_dir)
            pool = simulate.digit_pool(Xte, yte, per_class=40, rng=np.random.default_rng(args.seed + 1))
        except FileNotFoundError:
            print("MNIST not found, falling back to the built-in stroke font")
    strokes = simulate.equation(tokens, WIDTH, HEIGHT, rng, pool)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    build(strokes, args.video_in, args.hand_open, args.hand_closed,
          size=(WIDTH, HEIGHT), model_path=args.hand_model)
    print(f"wrote input video {args.video_in}")
    cmd_run(argparse.Namespace(model=args.model, source="video", input=args.video_in,
                               gesture="index", hand_model=args.hand_model, stride=1,
                               confidence=0.45, output=args.out, output_frames=args.frames_dir,
                               final_frame=args.final_frame, show=False, speak=False))


# -------------------------------------------------------------------- batch
def cmd_batch(args) -> None:
    model = _load_model(args.model)
    pool = None
    if not args.font_only:
        _, _, Xte, yte = dataset.load_mnist(args.mnist_dir)
        pool = simulate.digit_pool(Xte, yte, per_class=40, rng=np.random.default_rng(args.seed))
    rows = []
    for equation in args.equations:
        tokens = list(equation)
        rng = np.random.default_rng(args.seed)
        strokes = simulate.equation(tokens, WIDTH, HEIGHT, rng, pool)
        engine = Engine(model, WIDTH, HEIGHT, confidence_threshold=args.confidence)
        state = engine.state
        for frame, sample in ScriptedSource(strokes, size=(WIDTH, HEIGHT)):
            state = engine.step(frame, sample)
        truth_tokens = [t for t in tokens if t != "="]
        try:
            truth = format_number(solve(tokens_from_labels(truth_tokens)))
        except ExpressionError:
            truth = "invalid"
        rows.append({
            "written": equation,
            "read": state.expression,
            "answer": state.answer,
            "truth_answer": truth,
            "correct": state.answer == truth,
            "warning": state.warning,
            "error": state.error,
            "symbols": [{"label": s.label, "confidence": round(s.confidence, 3),
                         "low": s.low_confidence} for s in state.symbols],
        })
    print(json.dumps(rows, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(rows, fh, indent=2)


# --------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="airmath", description=__doc__)
    parser.add_argument("--model", default="models/glyph_model.pkl")
    parser.add_argument("--hand-model", default=DEFAULT_MODEL)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download-data", help="fetch MNIST and the MediaPipe hand model")
    p.add_argument("--mnist-dir", default="data/mnist")
    p.set_defaults(func=cmd_download_data)

    p = sub.add_parser("train", help="train the glyph classifier")
    p.add_argument("--mnist-dir", default="data/mnist")
    p.add_argument("--n-mnist", type=int, default=30000)
    p.add_argument("--n-aug", type=int, default=24000)
    p.add_argument("--n-air", type=int, default=15000)
    p.add_argument("--n-ops", type=int, default=1500)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="measure the pipeline on simulated air strokes")
    p.add_argument("--cases", type=int, default=200)
    p.add_argument("--out", default="eval/results.json")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("run", help="track a hand and solve what it writes")
    p.add_argument("--source", choices=["webcam", "video"], default="webcam")
    p.add_argument("--input", default="")
    p.add_argument("--output", default="")
    p.add_argument("--output-frames", default="")
    p.add_argument("--final-frame", default="")
    p.add_argument("--gesture", choices=["index", "pinch"], default="index")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--confidence", type=float, default=0.45)
    p.add_argument("--show", action="store_true")
    p.add_argument("--speak", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("demo", help="render a demo video from a scripted equation")
    p.add_argument("--equation", default="2+3=")
    p.add_argument("--out", default="assets/demo.mp4")
    p.add_argument("--video-in", default="assets/input_hand.mp4")
    p.add_argument("--frames-dir", default="")
    p.add_argument("--final-frame", default="assets/demo_final.png")
    p.add_argument("--hand-open", default="assets/pointing_up.jpg")
    p.add_argument("--hand-closed", default="assets/fist.jpg")
    p.add_argument("--mnist-dir", default="data/mnist")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--font-only", action="store_true")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("batch", help="run several equations through the engine")
    p.add_argument("--equations", nargs="+", default=["2+3=", "7-4=", "6*7=", "12+5=", "9-3="])
    p.add_argument("--mnist-dir", default="data/mnist")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--confidence", type=float, default=0.45)
    p.add_argument("--font-only", action="store_true")
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_batch)
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
