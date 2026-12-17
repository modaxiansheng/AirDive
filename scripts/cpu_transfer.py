"""CPU-only PRO fallback with the same local Qwen3.5 weights and skill registry."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from airdive_v2 import planner as ranking


def worker(weights):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        weights, dtype=torch.float32, local_files_only=True, use_safetensors=True,
        attn_implementation="sdpa").requires_grad_(False).eval()
    indices = [tokenizer.encode(k, add_special_tokens=False) for k in ranking.SKILLS]
    if not all(len(index) == 1 for index in indices):
        raise ValueError("Expected single-token skill labels")
    print(json.dumps(dict(ready=True, model=Path(weights).name, device="cpu", dtype="float32",
                          threads=4)), flush=True)
    for line in sys.stdin:
        instruction = json.loads(line)["instruction"]
        start = time.perf_counter()
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": ranking.prompt(instruction)}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) + "Answer: ("
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1]
            probs = logits[[i[0] for i in indices]].float().softmax(-1).tolist()
        choice = list(ranking.SKILLS)[probs.index(max(probs))]
        print(json.dumps(dict(route=ranking.NAMES[choice], scores=dict(zip(ranking.SKILLS, probs)),
                              model_ms=(time.perf_counter()-start)*1000)), flush=True)


class CPUPlanner(ranking.Planner):
    def __init__(self, python, weights):
        self.proc = subprocess.Popen(
            [python, "-u", "-m", "scripts.cpu_transfer", "--rank", str(weights)],
            env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                     CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
                     HF_HUB_DISABLE_PROGRESS_BARS="1"),
            text=True, stdout=subprocess.PIPE, stdin=subprocess.PIPE)
        try:
            self.info = self.read()
            if not self.info["ready"] or self.info["device"] != "cpu":
                raise RuntimeError("CPU ranker failed")
        except BaseException:
            self.close()
            raise


def main():
    from contextlib import ExitStack
    from unittest.mock import patch
    from airdive_transfer import evaluate as transfer
    from airdive_v3 import evaluate
    if "--mesa" not in sys.argv or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("This run requires CPU rendering with CUDA hidden")
    with ExitStack() as stack:
        stack.enter_context(transfer.transfer_skills())
        stack.enter_context(patch.object(evaluate, "Planner", CPUPlanner))
        evaluate.main()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rank"]:
        worker(sys.argv[2])
    else:
        main()
