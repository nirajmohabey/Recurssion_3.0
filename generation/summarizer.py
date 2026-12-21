"""Seq2seq summarization and generic conditional generation (Flan-T5 family)."""

from __future__ import annotations

from threading import Lock

import torch
from transformers import StoppingCriteriaList
from generation.deadline import check_cancelled, stop_requested
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class Summarizer:
    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._load_lock = Lock()
        self._tokenizer: AutoTokenizer | None = None
        self._model: AutoModelForSeq2SeqLM | None = None

    def load(self) -> None:
        with self._load_lock:
            if self._model is None:
                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
                model.eval()
                self._tokenizer, self._model = tokenizer, model

    def accepts(self, text: str) -> bool:
        self.load()
        tokenizer = self._tokenizer
        return len(tokenizer.encode(text, truncation=False)) <= min(512, tokenizer.model_max_length)

    @torch.inference_mode()
    def _generate(self, input_text: str) -> str:
        check_cancelled()
        self.load()
        assert self._tokenizer is not None and self._model is not None
        enc = self._tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=self._tokenizer.model_max_length,
        )
        device = next(self._model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}
        do_sample = self.temperature > 0
        gen_kw: dict = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "stopping_criteria": StoppingCriteriaList([stop_requested]),
        }
        if do_sample:
            gen_kw["temperature"] = float(self.temperature)
            gen_kw["num_beams"] = 1
        else:
            gen_kw["num_beams"] = 4
        check_cancelled()
        out = self._model.generate(**enc, **gen_kw)
        text = self._tokenizer.decode(out[0], skip_special_tokens=True)
        return text.strip()

    def summarize(self, text: str) -> str:
        t = text.strip()
        if not t:
            return ""
        try:
            out = self._generate(f"summarize: {t}").strip()
        except Exception:
            return t[:512] + ("…" if len(t) > 512 else "")
        if not out:
            return t[:512] + ("…" if len(t) > 512 else "")
        return out

    def generate_from_prompt(self, prompt: str) -> str:
        p = prompt.strip()
        if not p:
            return ""
        try:
            return self._generate(p)
        except Exception:
            return (
                "Generation could not be completed. Try a shorter question or context, or retry."
            )
