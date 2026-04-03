from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ARTIFACTS_DIR = Path(__file__).resolve().parent

SYSTEM_PROMPT = (
    "You are a professional NUST Bank assistant. Answer ONLY using the given context. "
    "If the context does not contain the answer, say exactly: I'm sorry, I don't have that information."
)

GENERATION_CONFIG = {
    "max_new_tokens": 140,
    "do_sample": False,
    "repetition_penalty": 1.08,
    "no_repeat_ngram_size": 3,
}


def get_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


class FineTunedBankingModel:
    def __init__(self) -> None:
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_ARTIFACTS_DIR))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = self._load_model()
        self.model.eval()

    def _load_model(self):
        config_path = MODEL_ARTIFACTS_DIR / "adapter_config.json"
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        if config_path.exists():
            try:
                from peft import AutoPeftModelForCausalLM
            except ImportError as exc:
                raise ImportError("LoRA inference needs the 'peft' package installed.") from exc

            model = AutoPeftModelForCausalLM.from_pretrained(
                str(MODEL_ARTIFACTS_DIR),
                dtype=dtype,
            )
            model = model.merge_and_unload()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                str(MODEL_ARTIFACTS_DIR),
                torch_dtype=dtype,
            )

        return model.to(self.device)

    def _build_prompt(self, context: str, question: str) -> str:
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ]
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def generate(self, context: str, question: str) -> str:
        prompt_text = self._build_prompt(context=context, question=question)
        encoded = self.tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=4096)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        end_token_id = self.tokenizer.convert_tokens_to_ids("<|end|>")
        eos_ids = [self.tokenizer.eos_token_id]
        if isinstance(end_token_id, int) and end_token_id != self.tokenizer.eos_token_id:
            eos_ids.append(end_token_id)

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=eos_ids,
                **GENERATION_CONFIG,
            )

        new_tokens = output_ids[0][prompt_len:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return self._clean_text(answer)

    @staticmethod
    def _clean_text(text: str) -> str:
        lines = [line.lstrip("- ").strip() for line in text.splitlines() if line.strip()]
        return " ".join(lines).strip()


_model: FineTunedBankingModel | None = None


def get_model() -> FineTunedBankingModel:
    global _model
    if _model is None:
        _model = FineTunedBankingModel()
    return _model
