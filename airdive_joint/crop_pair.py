"""Lossless paired RGB requests and order-invariant package selection.

Pass the original square crops to encode_request. Keep the Request locally and
pass only its packet to the scorer. A verified reply selects an index in the
original crop order, or None when the two views do not agree.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import zlib
from dataclasses import dataclass

import cv2
import numpy as np


SIDE = 192
TILE_BYTES = 3 * SIDE**2
MAX_PACKET = 370_000


@dataclass(frozen=True)
class Request:
    packet: bytes
    raw_sha: str
    mode: str
    reverse: bool


@dataclass(frozen=True)
class Decoded:
    target: str
    mode: str
    rgb: bytes


def _side(n):
    if type(n) is not int or not 24 <= n <= SIDE:
        raise ValueError("Expected a square side from 24 to 192 pixels")


def _settings(target, codec, mode):
    if not isinstance(target, str) or not target.strip() or len(target) >= 100:
        raise ValueError("Expected a short nonempty target")
    if codec not in ("raw", "compact") or mode not in ("batch", "serial"):
        raise ValueError("Unknown codec or scoring mode")


def project_crop(frame, proposal):
    """Project a measured XY, height and planar size into a calibrated RGB view.

    frame.camera.T maps camera coordinates to world coordinates. All lengths
    use the units of frame.table_z. Return an unscaled copy of the pixels.
    """
    camera = frame.camera
    rgb = camera.rgb
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB byte image")
    k, pose = np.asarray(camera.K, float), np.asarray(camera.T, float)
    xy, size = np.asarray(proposal["xy"], float), np.asarray(proposal["size"], float)
    height = float(proposal["height"])
    if (k.shape != (3, 3) or pose.shape != (4, 4) or xy.shape != (2,) or size.shape != (2,)
            or not all(np.isfinite(x).all() for x in (k, pose, xy, size))
            or min(k[0, 0], k[1, 1], height, *size) <= 0):
        raise ValueError("Invalid geometry or calibration")
    world = np.r_[xy, frame.table_z + 0.67 * height]
    point = pose[:3, :3].T @ (world - pose[:3, 3])
    if not np.isfinite(point).all() or point[2] <= 0:
        raise ValueError("Expected a visible point in front of the camera")
    u, v = map(int, np.rint((k @ point)[:2] / point[2]))
    radius = math.ceil(max(size) * k[0, 0] / point[2] * 0.91)
    _side(2 * radius)
    h, w = rgb.shape[:2]
    if u < radius or v < radius or u + radius > w or v + radius > h:
        raise ValueError("Clipped crop")
    return rgb[v-radius:v+radius, u-radius:u+radius].copy()


def _resize(crops):
    # Some accelerated cubic kernels round differently on byte images.
    ipp = getattr(cv2, "ipp", None)
    restore = ipp is not None and ipp.useIPP()
    if restore:
        ipp.setUseIPP(False)
    try:
        return b"".join(cv2.resize(tile, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC).tobytes()
                        for tile in crops)
    finally:
        if restore:
            ipp.setUseIPP(True)


def encode_request(crops, target, *, reverse=False, codec="compact", mode="batch"):
    """Build one newline-terminated JSON packet and an independent pixel digest."""
    _settings(target, codec, mode)
    if type(reverse) is not bool or not isinstance(crops, (tuple, list)) or len(crops) != 2:
        raise ValueError("Expected two crops and a boolean order flag")
    ordered = crops[::-1] if reverse else crops
    for image in ordered:
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3:
            raise ValueError("Expected RGB byte arrays")
        _side(image.shape[0])
        if image.shape != (image.shape[0], image.shape[0], 3):
            raise ValueError("Expected square RGB crops")
    rgb = _resize(ordered)
    if codec == "compact":
        compressed = zlib.compress(b"".join(tile.tobytes() for tile in ordered), level=6)
        fields = dict(sides=[len(tile) for tile in ordered], body=base64.b64encode(compressed).decode("ascii"))
    else:
        fields = dict(body=base64.b64encode(rgb).decode("ascii"), sides=[SIDE, SIDE])
    fields.update(target=target, mode=mode, codec=codec)
    packet = (json.dumps(fields, separators=(",", ":")) + "\n").encode("ascii")
    if len(packet) >= MAX_PACKET:
        raise ValueError("Packet too large")
    return Request(packet, hashlib.sha256(rgb).hexdigest(), mode, reverse)


def _unique(fields):
    values = dict(fields)
    if len(values) != len(fields):
        raise ValueError("Duplicate field")
    return values


def decode_request(packet):
    """Decode one bounded message and reconstruct the ordered RGB tiles."""
    if (not isinstance(packet, bytes) or len(packet) >= MAX_PACKET or not packet.endswith(b"\n")
            or packet.count(b"\n") != 1):
        raise ValueError("Expected a single bounded line")
    try:
        data = json.loads(packet.decode("ascii"), object_pairs_hook=_unique)
    except (RecursionError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed packet") from exc
    if not isinstance(data, dict) or set(data) != {"body", "sides", "target", "mode", "codec"}:
        raise ValueError("Invalid packet fields")
    _settings(data["target"], data["codec"], data["mode"])
    sides = data["sides"]
    if not isinstance(sides, list) or len(sides) != 2 or not isinstance(data["body"], str):
        raise ValueError("Invalid side lengths or payload")
    for n in sides:
        _side(n)
    try:
        payload = base64.b64decode(data["body"], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Malformed base64") from exc
    if data["codec"] == "raw":
        if sides != [SIDE, SIDE] or len(payload) != 2 * TILE_BYTES:
            raise ValueError("Incorrect raw RGB dimensions")
        rgb = payload
    else:
        expected = 3 * sum(n * n for n in sides)
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(payload, expected + 1)
        except zlib.error as exc:
            raise ValueError("Invalid compressed RGB") from exc
        if len(raw) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Truncated, oversized or trailing crop data")
        split = 3 * sides[0]**2
        tiles = (np.frombuffer(chunk, dtype=np.uint8).reshape(n, n, 3)
                 for chunk, n in zip((raw[:split], raw[split:]), sides))
        rgb = _resize(tiles)
    return Decoded(data["target"], data["mode"], rgb)


def consensus(scores, reverse=False):
    """Map both left/right votes back to the original proposal order."""
    if type(reverse) is not bool or not isinstance(scores, (tuple, list)) or len(scores) != 2:
        raise ValueError("Expected two votes and a boolean order flag")
    votes = []
    for i, row in enumerate(scores):
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ValueError("Expected left and right scores")
        try:
            valid = all(type(x) in (float, int) and math.isfinite(x) for x in row)
        except OverflowError as exc:
            raise ValueError("Score out of range") from exc
        if not valid:
            raise ValueError("Expected finite numeric scores")
        left, right = row
        votes.append(None if left == right else int(right > left) ^ i ^ int(reverse))
    return votes[0] if votes[0] == votes[1] else None


def select(request, reply, *, expected_n=None):
    """Verify the RGB digest and mode before interpreting a scorer reply."""
    if not isinstance(request, Request) or not isinstance(reply, dict):
        raise ValueError("Expected a request and a reply")
    if reply.get("raw_sha") != request.raw_sha or reply.get("mode") != request.mode:
        raise ValueError("RGB digest or scoring mode mismatch")
    if expected_n is not None and (type(expected_n) is not int or expected_n < 0
                                   or type(reply.get("n")) is not int or reply["n"] != expected_n):
        raise ValueError("Unexpected response sequence")
    return consensus(reply.get("scores"), request.reverse)


def qwen_reply(packet, processor, model, *, device=None):
    """Score both orders with a caller-supplied Qwen3.5-4B in evaluation mode.

    The processor and model must already be loaded. Batch mode runs one
    forward pass. Serial mode runs one pass per ordering. No tokens are generated.
    """
    data = decode_request(packet)
    from PIL import Image
    import torch

    if getattr(model, "training", False):
        raise ValueError("Set the model to evaluation mode")
    token_ids = [processor.tokenizer.encode(letter, add_special_tokens=False) for letter in ("L", "R")]
    if not all(len(ids) == 1 and type(ids[0]) is int and ids[0] >= 0 for ids in token_ids) or token_ids[0] == token_ids[1]:
        raise ValueError("Expected distinct single-token labels")
    labels = [ids[0] for ids in token_ids]
    tiles = [Image.frombytes("RGB", (SIDE, SIDE), data.rgb[i:i+TILE_BYTES]) for i in (0, TILE_BYTES)]
    boards = []
    for first in (0, 1):
        board = Image.new("RGB", (2 * SIDE, SIDE))
        board.paste(tiles[first], (0, 0))
        board.paste(tiles[1-first], (SIDE, 0))
        boards.append(board)
    text = ("Two product closeups are shown side by side. Read both package labels. "
            f"Which side shows {data.target}? Output L for left, R for right. One letter only.")
    content = [{"type": "image"}, {"type": "text", "text": text}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
    scores = []
    with torch.inference_mode():
        for images in ([boards] if data.mode == "batch" else [[b] for b in boards]):
            inputs = processor(text=[prompt] * len(images), images=images, return_tensors="pt",
                               add_special_tokens=False).to(model.device if device is None else device)
            batch, length = inputs["input_ids"].shape
            if batch != len(images) or not 0 < length <= 512:
                raise ValueError("Unexpected input dimensions")
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            scores.extend(logits[:, -1, labels].float().cpu().tolist())
    consensus(scores)
    return dict(scores=scores, mode=data.mode, raw_sha=hashlib.sha256(data.rgb).hexdigest())
