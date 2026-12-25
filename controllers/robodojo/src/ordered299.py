"""One ordered look-ahead window on a public RGB image. No model or policy forks.

Use only in a pinned controller with an unconditional run of text prompts on a
stationary frame. One thread owns the existing ExactMasks/Sam3Pipe path while
the main thread fits geometry. No simulator, host tools or actions in this thread.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import monotonic
import numpy as np


class OrderedMasks:
    def __init__(self, delegate):
        self.delegate = delegate
        self._pending = deque()
        self._closed = False
        self._pool = self._frame = self._fault = None
        self.audit = dict(mode='ordered-exact-v1', planned=0, issued=0, consumed=0,
                          worker_s=0., wait_s=0., prior_work_s=0., overlap_s=0.)

    def bind(self, robot):
        robot.plan_same_rgb = self.plan

    def _fail(self, reason):
        self._fault = reason
        for _, task in self._pending:
            task.cancel()
        raise RuntimeError('ordered RGB: ' + reason)

    def _infer(self, phrase):
        if self._fault is not None:
            raise RuntimeError('ordered RGB: stopped')
        self.audit['issued'] += 1
        try:
            return self.delegate.segment(self._frame, text_prompt=phrase,
                                         min_score=self._threshold, point=None)
        except BaseException:
            self._fault = 'worker exception'
            raise
        finally:
            self.audit['worker_s'] = monotonic() - self._start

    def plan(self, image, phrases, min_score=.2):
        if self._closed:
            raise RuntimeError('ordered RGB: closed episode')
        if self._pool is not None or self.audit['planned'] or self.audit['mode'] != 'ordered-exact-v1':
            self._fail('window already started')
        pixels = np.asarray(image)
        if (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3
                or not 0 < pixels.size <= 1920*1080*3):
            self._fail('invalid RGB')
        if (type(phrases) not in (list,tuple) or not 1 <= len(phrases) <= 24
                or any(type(p) is not str or not p.strip() or len(p)>1024 for p in phrases)
                or not 0 <= float(min_score) <= 1):
            self._fail('invalid plan')
        # Bound raw candidate masks plus the one copied RGB frame. When a
        # window cannot be started, no model requests have been issued.
        if pixels.shape[0] * pixels.shape[1] * (3 + len(phrases)) > 8 << 20:
            self.audit.update(mode='serial-budget')
            return
        try:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ordered-rgb')
            # Test startup *before* submitting anything to the segmentation service.
            self._pool.submit(int).result()
        except (RuntimeError, OSError):
            self._stop()
            self.audit.update(mode='serial-start-fallback')
            return
        self._frame = pixels.copy(order='C')
        self._frame.setflags(write=False)
        self._threshold = float(min_score)
        self.audit.update(planned=len(phrases), rgb_sha256=sha256(self._frame).hexdigest(),
                          prompts=list(phrases), min_score=self._threshold)
        self._start = monotonic()
        for phrase in phrases:
            self._pending.append((phrase, self._pool.submit(self._infer, phrase)))

    def segment(self, image, text_prompt=None, min_score=.2, *, point=None):
        if self._closed:
            raise RuntimeError('ordered RGB: closed episode')
        if self._fault is not None:
            self._fail(self._fault)
        if not self._pending:
            return self.delegate.segment(image, text_prompt=text_prompt, min_score=min_score, point=point)
        phrase, job = self._pending[0]
        rgb = np.asarray(image)
        if (point is not None or phrase != text_prompt or float(min_score) != self._threshold
                or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (3,4)
                or not np.array_equal(rgb[..., :3], self._frame)):
            self._fail('frame or prompt diverged')
        start = monotonic()
        if not self.audit['consumed']:
            self.audit['prior_work_s'] = start-self._start
        try:
            result = job.result()
        except BaseException:
            self._fail('worker exception')
        if hasattr(self.delegate, 'proc'):
            proc = self.delegate.proc
            if proc is None or proc.poll() is not None:
                self._fail('segmentation process exited')
        self.audit['wait_s'] += monotonic()-start
        self.audit['consumed'] += 1
        self._pending.popleft()
        if not self._pending:
            self._stop()
        return result

    def _stop(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = self._frame = None
            self.audit['overlap_s'] = min(self.audit['worker_s'], self.audit['prior_work_s'])

    def barrier(self):
        if self._fault is not None or self._pending:
            self._fail(self._fault or 'missing planned queries')
        if len({self.audit[k] for k in ('issued','planned','consumed')}) != 1:
            self._fail('accounting mismatch')

    def close(self):
        if self._closed:
            return
        try:
            self._stop()
            self.barrier()
        finally:
            self._closed = True
            self._pending.clear()
            self.delegate = self._pool = self._frame = None
