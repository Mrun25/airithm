# Airithm

Write an arithmetic expression in the air with your fingertip. Draw `=` and the answer appears.

![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![Tests](https://img.shields.io/badge/tests-33%20passing-1f7a4d)
![License](https://img.shields.io/badge/license-MIT-1f7a4d)

![Airithm solving 2+3 in the air](docs/demo.gif)

*The full-quality clip is [`docs/demo.mp4`](docs/demo.mp4) (10.8 s, 30 fps). The frame at the end of the run is [`docs/still.png`](docs/still.png), and [`docs/drawing.png`](docs/drawing.png) catches it mid-equation.*

## The problem

Writing in the air gives you nothing to write on. A fingertip seen in one camera frame is just a dot, so a symbol only exists if the ink is remembered from frame to frame; a symbol only ends when the hand lifts; and something has to decide when the expression is finished and worth evaluating. Then comes the part that decides whether the thing works at all: recognising digits drawn in the air. A classifier trained on scanned handwriting falls apart on finger strokes, because air writing is wide, wobbly, overshot and drawn in a different order from the way people print. Airithm does the whole path - camera to answer - and measures the recognition honestly instead of hiding it behind a demo that only ever writes `2+3`.

## How it works

![Pipeline diagram](docs/architecture.png)

A frame comes in from a webcam or a video file. MediaPipe's hand landmarker finds 21 landmarks; landmark 8 is the index fingertip. An extended index finger means pen down (thumb-to-index pinch is the alternative), with hysteresis on the threshold so the pen cannot chatter between frames. Every pen-down sample is drawn onto a canvas that persists, and the vector strokes are kept alongside the raster layer.

When the hand lifts, the stroke that just ended becomes a symbol candidate. Strokes whose horizontal extents overlap are merged back into one symbol, because `+`, `=`, `4` and many `5`s are drawn in more than one stroke. The groups are ordered left to right. The last group is tested for `=`: two (or three) short horizontal bars, stacked, overlapping in x. That is the trigger.

Each symbol is then framed the way MNIST digits are framed - cropped to its ink, scaled so its longest side is 20 px, centred on its centre of mass in a 28x28 box - and classified by an MLP over the 784 pixel values plus a 441-dimensional HOG descriptor. Adjacent digits merge into one number, the token list goes through a recursive-descent parser, the tree is walked, and the answer is drawn on the frame next to the expression.

| file | what lives there |
| --- | --- |
| `airmath/tracking.py` | MediaPipe hand tracking, pen gesture with hysteresis, webcam and video sources |
| `airmath/canvas.py` | the persistent ink canvas, stroke records, undo |
| `airmath/segments.py` | grouping strokes into symbols, geometric `=` detection |
| `airmath/glyph.py` | MNIST-style framing and the HOG features |
| `airmath/model.py` | the classifier wrapper: load, predict, confidence |
| `airmath/expr.py` | token assembly, recursive-descent parser, tree evaluation |
| `airmath/pipeline.py` | the engine that ties one frame at a time together |
| `airmath/render.py` | overlay: ink, per-symbol labels, expression, answer |
| `airmath/simulate.py` | stroke simulator: bitmap to pen strokes, operators, equation layout |
| `airmath/dataset.py` | MNIST loading and the air-writing augmentation |
| `airmath/train.py` | training script |
| `airmath/evaluate.py` | the measurement harness behind the numbers below |
| `airmath/handvideo.py` | builds the demo input video from a hand photograph |
| `airmath/cli.py` | `run`, `demo`, `batch`, `eval`, `train`, `download-data` |

## Design decisions

**`=` is detected from stroke geometry, not from a learned label.** The trigger for evaluation is the one decision the whole program hangs on. Putting it behind the classifier would mean a misread `=` silently turns an equation into a longer number - which is exactly what happened while this was being built, before the geometric test existed. Two stacked horizontal bars are a shape, and a shape can be tested directly.

**The canvas persists across frames.** The alternative - classifying each frame's fingertip - throws away the only thing that makes air writing legible. Keeping the ink also makes the vector strokes available for segmentation, which a raster-only canvas would have to reconstruct.

**The parser and tree walk replace `eval()`.** Recognised symbols are untrusted input: the classifier can return anything in its label set, and the label set is only safe by convention. A recursive-descent parser plus an explicit tree walk means the worst case is a wrong number, never execution. It also gives proper precedence and real error messages for malformed input.

**The domain gap is treated as the problem, not hidden.** MNIST digits are scanned pen strokes; air writing is a wide fingertip path with overshoot. Training mixes plain MNIST, air-augmented MNIST (rotation, slant, elastic bend, a thicker pen), MNIST digits traced into stroke trajectories and re-rendered, and simulated operator strokes. Evaluation happens on stroke input through the whole pipeline, not on MNIST test images.

**Two signals for pen state, one for the trigger.** Pen up/down uses a threshold with hysteresis because a jittery pen state ruins a stroke. Evaluation uses geometry because a wrong trigger ruins the answer.

## Results

| measurement | result |
| --- | --- |
| whole pipeline, 200 simulated air-written equations | **88.0 %** exact expression, **88.0 %** correct answer |
| per-symbol recognition, 525 symbols | **96.76 %** |
| segmentation, 200 equations | **95.5 %** |
| MNIST test digits, 2,000 samples | **98.45 %** |
| simulated operator strokes, 600 samples | **99.83 %** |
| hand-checked equations through the engine | 7 / 7 correct: `2+3=5`, `7-4=3`, `6*7=42`, `12+5=17`, `9-3=6`, `8+5=13`, `3*4=12` |

Trained on 73,500 glyphs: 30,000 MNIST digits, 24,000 air-augmented, 15,000 traced into strokes, 4,500 simulated operators. Reproduce with `python -m airmath.cli eval --cases 200`; raw output and the first failures are in [`eval/results.json`](eval/results.json).

Weak classes are the ones with multi-stroke shapes - `8`, `3`, `9` at 83-89 % - while `0`, `1` and `7` sit near 100 %.

## Limitations

- **The evaluation set is simulated.** No camera was available while this was built, so no real air-written arithmetic was used. Digits are taken from MNIST, thinned to a skeleton, walked into ordered pen strokes, given tremor, overshoot, slant and scale jitter, then drawn through the real canvas, segmentation and recognition code. That makes the numbers honest for the pipeline and optimistic for the world: real hands occlude themselves, drift, and write shapes the simulator does not produce. Replacing this with recorded air writing is the first item on the roadmap.
- **The demo video is a real hand photograph on a scripted path.** The script decides where the hand is; the fingertip that draws comes from landmark detection on each frame, never from the script. It exercises tracking, drawing, segmentation and recognition end to end, but it is not a person standing in front of a camera.
- **A wrong answer can be silent.** In the evaluation, `4+9` was read as `4+1` with the `9` scored at 0.99, and the program displayed `= 5`. A low-confidence symbol gets an amber box and an "answer may be wrong" note, but that warning only fires under the confidence threshold, and none of the observed failures were low confidence.
- **Segmentation splits digits occasionally.** `4+9` once became `411+9`: a stroke broken in two with a wide enough gap looks like a symbol boundary.
- **Operators are trained on simulated strokes.** There is no public corpus of air-written operators, so `+`, `-` and `×` are learned from generated strokes and tested on generated strokes. That number is the most optimistic one in the table.

## Quickstart

```bash
git clone https://github.com/Mrun25/airithm.git
cd airithm
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m airmath.cli download-data        # MNIST + the MediaPipe hand model
python -m airmath.cli train                # ~90 s on a laptop CPU
python -m airmath.cli eval --cases 200     # the numbers above

python -m airmath.cli run --source webcam --show
python -m airmath.cli run --source video --input clip.mp4 --output solved.mp4
python -m airmath.cli demo  --equation "2+3=" --out docs/demo.mp4
python -m airmath.cli batch --equations "2+3=" "7-4=" "6*7="
```

Write with your fingertip, lift to end a symbol, draw `=` to get the answer. In the live window `c` clears the canvas, `e` evaluates without drawing `=`, and `q` quits. `--speak` reads the answer aloud if a local TTS binary (`espeak`, `say` or `spd-say`) is installed.

`python -m airmath.cli run --source webcam --gesture pinch` switches to thumb-to-index pinch for pen down.

## Repo layout

```
airmath/            the package (see the table above)
tests/              33 tests: parser, segmentation, framing, gesture, end-to-end
scripts/            make_architecture.py - regenerates docs/architecture.png
docs/               demo.mp4, demo.gif, still.png, drawing.png, architecture.png
models/             trained model + hand landmarker (downloaded, gitignored)
data/               MNIST (downloaded, gitignored)
eval/               results.json - the numbers in this README
```

## Tests

```bash
python -m pytest -q
```

33 tests covering expression parsing and evaluation (precedence, malformed input, division by zero, no `eval`), stroke grouping and `=` detection, MNIST-style framing and translation invariance, gesture hysteresis, and three equations solved end to end from strokes.

## Roadmap

- Record real air-written digits and operators on a webcam and publish the accuracy on them next to the simulated number.
- Replace the geometry-only `=` test with geometry plus a temporal check, so a sloppily drawn `=` still triggers.
- Reject instead of guessing: when the top two classes are close, show `?` rather than a confident digit.
- Multi-digit and bracketed expressions drawn across a wider canvas, with a scrollable ink layer.
- Small CNN in place of the MLP, trained on the same mixed data, to see whether the multi-stroke digits (`8`, `3`, `9`) close the gap.
- Optional spoken answers with a bundled offline TTS.

## License

MIT - see [LICENSE](LICENSE).
