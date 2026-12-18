"""Synthetic tests for the two-crop protocol. No model weights are required."""
import base64
from contextlib import nullcontext
import hashlib
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zlib

import numpy as np

from airdive_joint import crop_pair as pair


def tiles():
    red = np.full((24, 24, 3), (240, 10, 30), np.uint8)
    blue = np.full((56, 56, 3), (10, 20, 190), np.uint8)
    return [red, blue]


def line(values):
    return json.dumps(values, separators=(",", ":")).encode() + b"\n"


class CropPairTests(unittest.TestCase):
    def test_unscaled_projection_and_clipping(self):
        rgb = np.arange(72 * 80 * 3, dtype=np.uint8).reshape(72, 80, 3)
        camera = SimpleNamespace(rgb=rgb, K=np.array([[100, 0, 40], [0, 100, 36], [0, 0, 1]]), T=np.eye(4))
        frame = SimpleNamespace(camera=camera, table_z=0.933)
        candidate = dict(xy=(0, 0), size=(0.13, 0.09), height=0.1)
        crop = pair.project_crop(frame, candidate)
        np.testing.assert_array_equal(crop, rgb[24:48, 28:52])
        self.assertFalse(np.shares_memory(rgb, crop))
        for changes in (dict(xy=(-0.35, 0)), dict(xy=(0, float("nan"))), dict(size=(0.01, 0.01))):
            with self.assertRaises(ValueError):
                pair.project_crop(frame, {**candidate, **changes})
        frame.table_z = -1.0
        with self.assertRaises(ValueError):
            pair.project_crop(frame, candidate)

    def test_exact_wire_and_reversal(self):
        crops = tiles()
        for reverse in (False, True):
            order = crops[::-1] if reverse else crops
            body = zlib.compress(b"".join(c.tobytes() for c in order), 6)
            expected = dict(sides=[len(c) for c in order], body=base64.b64encode(body).decode(),
                            target="tea", mode="batch", codec="compact")
            compact = pair.encode_request(crops, "tea", reverse=reverse)
            self.assertEqual(compact.packet, line(expected))
            decoded = pair.decode_request(compact.packet)
            raw = pair.encode_request(crops, "tea", codec="raw", reverse=reverse)
            self.assertEqual(raw.packet, line(dict(body=base64.b64encode(decoded.rgb).decode(),
                                                   sides=[192, 192], target="tea", mode="batch", codec="raw")))
            self.assertEqual(pair.decode_request(raw.packet), decoded)
            self.assertEqual(decoded.rgb[:3], order[0][0, 0].tobytes())
            self.assertEqual(hashlib.sha256(decoded.rgb).hexdigest(), compact.raw_sha)
            self.assertEqual(compact.raw_sha, raw.raw_sha)
            self.assertLess(len(compact.packet), len(raw.packet))

    def test_different_strides_and_maximum_dimensions(self):
        rng = np.random.default_rng(0)
        crops = [rng.integers(256, size=(n, n, 3), dtype=np.uint8)[:, ::-1] for n in (191, 192)]
        raw = pair.encode_request(crops, "tea", codec="raw")
        compact = pair.encode_request(crops, "tea")
        self.assertEqual(pair.decode_request(raw.packet), pair.decode_request(compact.packet))

    def test_input_validation(self):
        for shape in [(23, 23, 3), (193, 193, 3), (28, 25, 3), (24, 24), (24, 24, 4)]:
            with self.assertRaises(ValueError):
                pair.encode_request([np.zeros(shape, np.uint8)] * 2, "tea")
        for options in (dict(codec="other"), dict(mode="missing"), dict(reverse=1)):
            with self.assertRaises(ValueError):
                pair.encode_request(tiles(), "tea", **options)
        for target in ("  ", "a" * 100, None):
            with self.assertRaises(ValueError):
                pair.encode_request(tiles(), target)

    def test_bounded_decoder(self):
        packet = pair.encode_request(tiles(), "tea").packet
        obj = json.loads(packet)
        stream = base64.b64decode(obj["body"])
        bad = [packet[:-1], packet + packet, b"\n", b"[" * 1200 + b"\n",
               b"x" * pair.MAX_PACKET + b"\n", b'{"body":"",' + packet[1:]]
        for fields in (dict(sides=[True, 56]), dict(sides=[192]), dict(sides=[24, 57]),
                       dict(sides=[24, 193]), dict(body="??"), dict(codec="raw"), dict(extra=None)):
            bad.append(line({**obj, **fields}))
        for binary in (stream + stream, stream[:-1], b"broken", zlib.compress(b"x" * 1_000_000)):
            bad.append(line({**obj, "body": base64.b64encode(binary).decode()}))
        for message in bad:
            with self.assertRaises(ValueError):
                pair.decode_request(message)

    def test_votes_and_response_binding(self):
        scores = [[4, 1], [1, 5]]
        for reverse in (False, True):
            req = pair.encode_request(tiles(), "tea", reverse=reverse)
            reply = dict(scores=scores, mode="batch", raw_sha=req.raw_sha, n=1)
            self.assertEqual(pair.select(req, reply, expected_n=1), int(reverse))
            for changes in (dict(raw_sha="0" * 64), dict(mode="serial"), dict(n=2), dict(n=True)):
                with self.assertRaises(ValueError):
                    pair.select(req, {**reply, **changes}, expected_n=1)
            other = pair.encode_request(tiles(), "tea", reverse=not reverse)
            with self.assertRaises(ValueError):
                pair.select(other, reply)
        self.assertEqual(pair.consensus([[0, 1], [1, 0]]), 1)
        for votes in ([[3, 3], [1, 0]], [[1, 0], [3, 3]], [[1, 0], [1, 0]]):
            self.assertIsNone(pair.consensus(votes))
        for bad in (float("nan"), float("inf"), False, "1", None):
            with self.assertRaises(ValueError):
                pair.consensus([[1, 1], [bad, 2]])
        for bad in ([], [1, 2], [[1], [1, 2]], None):
            with self.assertRaises(ValueError):
                pair.consensus(bad)

    def test_batch_and_serial_with_stubs(self):
        class Inputs(dict):
            def to(self, device):
                return self

        seen = []

        def processor_call(*, text, images, return_tensors, add_special_tokens):
            self.assertEqual(return_tensors, "pt")
            self.assertFalse(add_special_tokens)
            self.assertEqual(len(text), len(images))
            first = [img.getpixel((0, 0)) for img in images]
            for img in images:
                self.assertEqual(img.size, (384, 192))
                self.assertNotEqual(img.getpixel((0, 0)), img.getpixel((192, 0)))
            seen.append(first)
            return Inputs(input_ids=SimpleNamespace(shape=(len(images), 32)))

        def forward(**kwargs):
            self.assertFalse(kwargs["use_cache"])
            self.assertEqual(kwargs["logits_to_keep"], 1)
            logits = MagicMock()
            values = [[4, 1] if color[0] > color[2] else [1, 4] for color in seen[-1]]
            logits.__getitem__.return_value.float.return_value.cpu.return_value.tolist.return_value = values
            return SimpleNamespace(logits=logits)

        processor = MagicMock(side_effect=processor_call)
        processor.tokenizer.encode.side_effect = lambda letter, **kwargs: [ord(letter)]
        processor.apply_chat_template.return_value = "prompt"
        with patch.dict(sys.modules, torch=SimpleNamespace(inference_mode=nullcontext)):
            for mode in ("batch", "serial"):
                seen.clear()
                request = pair.encode_request(tiles(), "tea", mode=mode, reverse=True)
                reply = pair.qwen_reply(request.packet, processor, forward, device="cpu")
                self.assertEqual(pair.select(request, reply), 0)
                self.assertEqual(list(map(len, seen)), [2] if mode == "batch" else [1, 1])
            processor.tokenizer.encode.side_effect = lambda *args, **kwargs: [1]
            with self.assertRaises(ValueError):
                pair.qwen_reply(request.packet, processor, forward, device="cpu")


if __name__ == "__main__":
    unittest.main()
