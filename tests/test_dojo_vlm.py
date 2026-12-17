"""CPU tests for the streaming protocol. No checkpoint or simulator is loaded."""
import base64
from collections import deque
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from airdive.planner import PlanningError, Stream
from airdive.qwen import FrozenQwen, boxes
from scripts import dojo_vlm as vlm


class Processor:
    def __init__(self):
        self.calls = []
        self.tokenizer = self

    def decode(self, ids, skip_special_tokens):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "assistant\n"

    def __call__(self, *, text, images, **kwargs):
        self.calls[-1] += (text[0], images[0].size)
        return SimpleNamespace(to=lambda device: {})


def runtime(*answers):
    """Feed a prompt and then one character per step, stopping on the worker callback."""
    answers = iter(answers)
    model = Mock()
    model.eval.return_value.requires_grad_.return_value.to.return_value = model

    def generate(*, streamer, stopping_criteria, max_new_tokens, **kwargs):
        streamer.put(np.array([[999, 998]]))
        for char in next(answers)[:max_new_tokens]:
            streamer.put(np.array([ord(char)]))
            if stopping_criteria[0](None, None):
                break
        streamer.end()

    model.generate.side_effect = generate
    torch = Mock(inference_mode=nullcontext, bfloat16="bf16")
    torch.cuda.device_count.return_value = 1
    torch.cuda.get_device_properties.return_value.total_memory = 20 * 2**30
    torch.cuda.max_memory_allocated.return_value = 123 * 2**20
    torch.cuda.get_device_name.return_value = "test"
    torch.cuda.is_bf16_supported.return_value = True
    return Processor(), model, torch


def loopback(*answers):
    processor, model, torch = runtime(*answers)
    replies, events = deque(), []

    def send(**item):
        events.append(item)
        replies.append(json.dumps(item) + "\n")

    def write(line):
        vlm.respond(json.loads(line), processor, model, torch, send)

    client = FrozenQwen.__new__(FrozenQwen)
    client.info = {"model": "local"}
    client.size = 448
    client.proc = SimpleNamespace(stdin=SimpleNamespace(write=write, flush=lambda: None),
                                  stdout=SimpleNamespace(readline=replies.popleft))
    return client, events, processor, model


class ProjectionTests(unittest.TestCase):
    def test_non_square_round_trip_and_boundaries(self):
        for size in ((448, 224), (224, 448), (336, 448)):
            for box in ((0, 0, 1000, 1000), (117, 213, 573, 864)):
                text, complete = vlm.project(json.dumps(box)[1:], size, True)
                self.assertTrue(complete)
                expected = [round(n * dim / 1000) for n, dim in zip(box, size * 2)]
                self.assertEqual(json.loads(text), expected)
                projected = next(boxes(text, *size))
                for actual, n, dim in zip(projected, box, size * 2):
                    self.assertLessEqual(abs(actual - n), 500 / dim + .5)

    def test_reject_malformed_or_unrepresentable_boxes(self):
        for text in ("1001,0,999,1000]", "-1,0,100,200]", "5,9,4,11]", "0,1,1,400]",
                     "0,1,100,1]", "0.5,1,12,90]", "0,10,200]", "0,10,200,300,400]"):
            with self.subTest(text=text), self.assertRaises(PlanningError):
                vlm.project(text, (448, 224), True)

    def test_unclosed_coordinate_never_exposes_a_normalized_box(self):
        answer = 'push", [125,250,500,750], [625,250,875,1000]]'
        previous = ""
        for n in range(1, len(answer) + 1):
            text, _ = vlm.project(answer[:n], (448, 224), False)
            self.assertTrue(text.startswith(previous))
            if "]" not in answer[:n]:
                self.assertEqual(list(boxes(text, 448, 224)), [])
            previous = text
        self.assertEqual(json.loads(previous), ["push", [56, 56, 224, 168], [280, 56, 392, 224]])


class WorkerTests(unittest.TestCase):
    rgb = np.zeros((224, 448, 3), dtype=np.uint8)

    def test_explicit_objects_stream_before_destination_and_count_generated_tokens(self):
        a, b = "125,250,500,750]", "625,250,875,1000]"
        client, events, processor, model = loopback(a + " trailing", b + " trailing")
        trace, source = Stream(), []

        def ready(action, box):
            source.append((action, box, trace.text))

        plan = client.predict(self.rgb, "Place the cup onto the plate", [], trace, ready)
        self.assertEqual(source, [("pick", (125, 250, 500, 750), "[56,56,224,168]")])
        self.assertEqual(plan.source, source[0][1])
        self.assertEqual(plan.destination, (625, 250, 875, 1000))
        self.assertEqual(trace.tokens, len(a + b))
        self.assertEqual(trace.peak_mib, 123)
        self.assertLessEqual(trace.first_token_ms, trace.source_ms)
        self.assertLessEqual(trace.source_ms, trace.total_ms)
        self.assertEqual(events[-1], dict(done=True, tokens=len(a + b), peak_mib=123))
        self.assertEqual(model.generate.call_count, 2)
        for messages, opts, text, size in processor.calls:
            self.assertEqual(size, (448, 224))
            self.assertFalse(opts["enable_thinking"])
            self.assertTrue(opts["add_generation_prompt"])
            self.assertIn("0-1000", messages[0]["content"])
            self.assertTrue(text.endswith('[{"bbox_2d": ['))
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])

    def test_unparsed_instruction_uses_one_pass_and_normalized_history(self):
        client, _, processor, model = loopback('pull", [125,250,500,750], [625,250,875,1000]]')
        trace = Stream()
        plan = client.predict(self.rgb, "Open the drawer", ["[56,56,224,168] failed"], trace)
        self.assertEqual((plan.action, plan.source, plan.destination),
                         ("pull", (125, 250, 500, 750), (625, 250, 875, 1000)))
        self.assertEqual(model.generate.call_count, 1)
        messages, opts, text, _ = processor.calls[0]
        self.assertIn("[125, 250, 500, 750]", messages[1]["content"][1]["text"])
        self.assertTrue(text.endswith('["'))
        self.assertFalse(opts["enable_thinking"])

    def test_failed_source_does_not_consume_the_next_request(self):
        client, events, _, model = loopback("1001,2,900,990]", "0,0,1000,1000]")
        with self.assertRaises(PlanningError):
            client.predict(self.rgb, "Put the cup on the plate", [], Stream())
        plan = client.predict(self.rgb, "Press the switch", [], Stream())
        self.assertEqual(plan.source, plan.destination)
        self.assertEqual(plan.source, (0, 0, 1000, 1000))
        self.assertEqual(model.generate.call_count, 2)
        self.assertEqual(sum(bool(e.get("done")) for e in events), 2)

    def test_worker_offline_loading_and_json_protocol(self):
        processor, model, torch = runtime("0,0,1000,1000]", "125,250,500,750]")
        transformers = Mock()
        transformers.AutoProcessor.from_pretrained.return_value = processor
        load = transformers.Qwen3_5ForConditionalGeneration.from_pretrained
        load.return_value = model
        buf = io.BytesIO()
        Image.fromarray(self.rgb).save(buf, "PNG")
        line = json.dumps(dict(objects=["button"], instruction="Press the button", history=[],
                               image=base64.b64encode(buf.getvalue()).decode())) + "\n"
        pipe = io.StringIO()
        with TemporaryDirectory() as folder, patch.dict(sys.modules, torch=torch, transformers=transformers), \
                patch.dict(os.environ, AIRDIVE_MODEL_GIB="12", HF_HUB_OFFLINE="0"), \
                patch.object(sys, "__stdout__", pipe):
            vlm.worker(folder, io.StringIO(line * 2), vlm._send)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            load.assert_called_once_with(Path(folder).resolve(), local_files_only=True,
                                         trust_remote_code=False, use_safetensors=True,
                                         dtype="bf16", attn_implementation="sdpa")
            transformers.AutoProcessor.from_pretrained.assert_called_once_with(
                Path(folder).resolve(), local_files_only=True, trust_remote_code=False)
        torch.cuda.set_per_process_memory_fraction.assert_called_once_with(.5)
        events = list(map(json.loads, pipe.getvalue().splitlines()))
        self.assertTrue(events[0]["ready"])
        self.assertEqual(events[0]["allocator_limit_gib"], 10.)
        self.assertEqual(sum(bool(e.get("done")) for e in events), 2)
        self.assertEqual(events[-2]["text"], "[56,56,224,168]")
        self.assertTrue(events[-1]["done"])

    def test_invalid_gpu_count_memory_limit_or_precision_blocks_model_load(self):
        _, _, torch = runtime()
        transformers = Mock()
        for count, limit, bf16 in ((0, "10", True), (2, "10", True), (1, "0", True),
                                   (1, "nan", True), (1, "10", False)):
            torch.cuda.device_count.return_value = count
            torch.cuda.is_bf16_supported.return_value = bf16
            with self.subTest(count=count, limit=limit, bf16=bf16), \
                    patch.dict(sys.modules, torch=torch, transformers=transformers), \
                    patch.dict(os.environ, AIRDIVE_MODEL_GIB=limit), \
                    self.assertRaises((ValueError, RuntimeError)):
                vlm.worker(".", [], Mock())
        transformers.AutoProcessor.from_pretrained.assert_not_called()
