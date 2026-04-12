"""Seq2seq summarization and generic conditional generation (Flan-T5 family)."""

from __future__ import annotations

import torch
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
        self._tokenizer: AutoTokenizer | None = None
        self._model: AutoModelForSeq2SeqLM | None = None

    def _lazy_load(self) -> None:
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self._model.eval()

    @torch.inference_mode()
    def _generate(self, input_text: str) -> str:
        self._lazy_load()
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
        }
        if do_sample:
            gen_kw["temperature"] = float(self.temperature)
            gen_kw["num_beams"] = 1
        else:
            gen_kw["num_beams"] = 4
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
