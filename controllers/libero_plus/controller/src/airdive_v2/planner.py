"""One-pass semantic skill selection. The planner has no scene IDs or robot state."""
import json
import os
import subprocess
import sys
from time import perf_counter

SKILLS = {
    "A": "pack one or more items into a basket",
    "B": "transfer a bowl to a plate, stove or cabinet top, including from a drawer",
    "C": "operate a drawer or switch, push, handle a bottle, or put an item into a bowl",
    "D": "move mugs, a book, or coffee pots, including any accompanying actions",
}
NAMES = dict(zip(SKILLS, ["groceries", "bowls", "fixtures", "compound"]))


def prompt(instruction):
    options = "\n".join(f"({k}) {v}" for k, v in SKILLS.items())
    return ("Choose the one robotics skill most appropriate for this entire instruction. "
            "Return only one uppercase option letter.\n" + options + "\nInstruction: " + instruction)


def worker(weights):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU")
    torch.cuda.set_per_process_memory_fraction(
        11 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        weights, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
        attn_implementation="sdpa").requires_grad_(False).eval().to("cuda")
    ids = [tokenizer.encode(k, add_special_tokens=False) for k in SKILLS]
    assert all(len(i) == 1 for i in ids)
    indices = [i[0] for i in ids]
    print(json.dumps(dict(ready=True, gpu=torch.cuda.get_device_name(), model=os.path.basename(weights))), flush=True)
    for line in sys.stdin:
        instruction = json.loads(line)["instruction"]
        start = perf_counter()
        text = tokenizer.apply_chat_template(
            [{"role":"user", "content":prompt(instruction)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Answer: ("
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, indices]
            probs = logits.float().softmax(-1).tolist()
        choice = list(SKILLS)[probs.index(max(probs))]
        print(json.dumps(dict(route=NAMES[choice], scores=dict(zip(SKILLS, probs)),
                              model_ms=(perf_counter()-start)*1000,
                              peak_mib=round(torch.cuda.max_memory_allocated()/2**20))), flush=True)


class Planner:
    def __init__(self, python, weights):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   CUDA_VISIBLE_DEVICES=os.environ["AIRDIVE_DEVICE"], TOKENIZERS_PARALLELISM="false",
                   HF_HUB_DISABLE_PROGRESS_BARS="1")
        self.proc = subprocess.Popen([python, "-u", "-m", "airdive_v2.planner", str(weights)],
            env=env, text=True, stdout=subprocess.PIPE, stdin=subprocess.PIPE)
        try:
            self.info = self.read()
            if not self.info.get("ready"):
                raise RuntimeError("model failed to start")
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Qwen3.5 exited, see worker log")
        return json.loads(line)

    def predict(self, instruction):
        start = perf_counter()
        self.proc.stdin.write(json.dumps(dict(instruction=instruction))+"\n")
        self.proc.stdin.flush()
        result = self.read()
        result["request_ms"] = (perf_counter() - start) * 1000
        return result

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=10)
        self.proc.stdout.close()


if __name__ == "__main__":
    worker(sys.argv[1])
