"""Local open models through transformers.

For each question the prompt is read once. The model then writes six queries side by side:
the first one greedy, the others sampled. The schema at the start of the prompt is shared by all
questions about one database, so its attention cache is computed once and reused.
"""

import copy
import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, set_seed

from sql_truth.core.config import MAX_NEW_TOKENS, SAMPLES, SEED, TEMPERATURE, ModelSpec

FENCE = "```"


@dataclass(frozen=True)
class Generation:
    greedy_sql: str
    token_logprobs: list[float]  # of the greedy query, without the closing fence
    sampled_sql: list[str]
    cut_off: bool


def pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32


def clean_sql(text: str) -> str:
    return re.sub(r"\s+", " ", text.split(FENCE)[0]).strip().rstrip(";").strip()


class SqlWriter:
    def __init__(self, spec: ModelSpec) -> None:
        set_seed(SEED)
        self.device, dtype = pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(spec.hub_id, revision=spec.revision)
        self.model = (
            AutoModelForCausalLM.from_pretrained(spec.hub_id, revision=spec.revision, dtype=dtype)
            .to(self.device)
            .eval()
        )
        vocabulary = self.tokenizer.batch_decode([[i] for i in range(len(self.tokenizer))])
        stops = {i for i, text in enumerate(vocabulary) if FENCE in text}
        stops |= {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>")}
        self.stop_ids = torch.tensor(sorted(stops), device=self.device)
        self._shared_text = ""
        self._shared_cache: DynamicCache | None = None

    def _ids(self, text: str) -> torch.Tensor:
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        return encoded["input_ids"].to(self.device)

    def _read_prompt(self, shared: str, rest: str) -> tuple[torch.Tensor, DynamicCache]:
        if shared != self._shared_text:
            self._shared_cache = None
            if self.device == "mps":
                torch.mps.empty_cache()
            cache = DynamicCache(config=self.model.config)
            self.model(input_ids=self._ids(shared), past_key_values=cache, logits_to_keep=1)
            self._shared_text, self._shared_cache = shared, cache
        cache = copy.deepcopy(self._shared_cache)
        output = self.model(input_ids=self._ids(rest), past_key_values=cache, logits_to_keep=1)
        return output.logits[:, -1], cache

    @torch.inference_mode()
    def write(self, system: str, shared: str, rest: str, answer_start: str) -> Generation:
        opening = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
        closing = f"<|im_end|>\n<|im_start|>assistant\n{answer_start}"
        logits, cache = self._read_prompt(opening + shared, rest + closing)

        rows = 1 + SAMPLES
        cache.batch_repeat_interleave(rows)
        logits = logits.repeat(rows, 1)
        generator = torch.Generator().manual_seed(SEED)
        done = torch.zeros(rows, dtype=torch.bool, device=self.device)
        tokens: list[torch.Tensor] = []
        logprobs: list[torch.Tensor] = []
        for _ in range(MAX_NEW_TOKENS):
            logits = logits.float()
            greedy = logits[0].argmax()
            logprobs.append(torch.log_softmax(logits[0], dim=-1)[greedy])
            probabilities = torch.softmax(logits[1:] / TEMPERATURE, dim=-1).cpu()
            sampled = torch.multinomial(probabilities, 1, generator=generator)[:, 0]
            step = torch.cat([greedy[None], sampled.to(self.device)])
            step = torch.where(done, self.stop_ids[0], step)
            tokens.append(step)
            done = done | torch.isin(step, self.stop_ids)
            if bool(done.all()):
                break
            logits = self.model(input_ids=step[:, None], past_key_values=cache).logits[:, -1]

        table = torch.stack(tokens, dim=1).cpu()
        stopped = torch.isin(table, self.stop_ids.cpu())
        texts, lengths = [], []
        for row, stop in zip(table, stopped, strict=True):
            length = int(stop.nonzero()[0]) if stop.any() else len(row)
            lengths.append(length)
            texts.append(clean_sql(self.tokenizer.decode(row[:length])))
        return Generation(
            greedy_sql=texts[0],
            token_logprobs=[round(float(x), 5) for x in torch.stack(logprobs)[: lengths[0]].cpu()],
            sampled_sql=texts[1:],
            cut_off=not bool(stopped[0].any()),
        )
