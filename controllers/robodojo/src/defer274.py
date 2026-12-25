"""AirDive isolated RGB-D sorting candidate. Existing public views only.

After observing the demonstration, send all reset-frame labels to the original
segmenter in order. Compute 64 calibrated heights at reset exactly as before.
No additional environment commands. Never intended to replace an existing run.
"""
from contextlib import contextmanager
import hashlib

PIN = "d23bc5f4996c349d8a02fd1500b29ae76d3c3af8c6b5aa22af7f214acacd89f6"
PROGRAM = "imitate_sorting_sequence"


def rewrite(source):
    if hashlib.sha256(source.encode()).hexdigest() != PIN:
        raise ValueError("Unexpected sorting controller")
    source = source.replace("def step0_sam():", "def step0_cameras():", 1)
    i = source.index("    for cam, (K, E) in cams.items():")
    j = source.index("    far_hits =", i)
    start, body = source[i:j].split("\n", 1)
    source = (source[:i] + "    return cams\n\n\ndef step0_sam(cams):\n" + start +
              "\n        with robo.initial_phrases(cam):\n" +
              "".join("    " + line for line in body.splitlines(keepends=True)) + source[j:])
    source = source.replace(
        "    step0_sam()\n    far_heights_step0()\n    Tm, nfr = watch_demo()\n",
        "    cams = step0_cameras()\n    far_heights_step0()\n    Tm, nfr = watch_demo()\n    step0_sam(cams)\n", 1)
    return "# Modified by AirDive. Label recorded public RGB after the demonstration.\n" + source


class DelayedMasks:
    """One proxy per episode in a single-threaded controller process."""

    def __init__(self, segmenter):
        self.segmenter = segmenter
        self.reset_rgb = None
        self.audit = []

    def bind(self, robot):
        @contextmanager
        def initial_phrases(camera):
            if self.reset_rgb is not None:
                raise RuntimeError("Nested reset-frame access")
            rgb = robot.image(camera, step=0)
            info = dict(camera=camera, observation_step=0, prompts=0,
                        rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
            self.audit.append(info)
            self.reset_rgb = rgb
            try:
                yield
            finally:
                self.reset_rgb = None
        robot.initial_phrases = initial_phrases

    def segment(self, image, text_prompt=None, min_score=.2, *, point=None):
        if self.reset_rgb is not None:
            if point is not None or not text_prompt or image.shape != self.reset_rgb.shape:
                raise ValueError("Expected a text query on a recorded RGB view")
            self.audit[-1]["prompts"] += 1
            image = self.reset_rgb
        return self.segmenter.segment(image, text_prompt=text_prompt, min_score=min_score, point=point)
