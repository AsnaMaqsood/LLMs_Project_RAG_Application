from __future__ import annotations

from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from embeddings import clean_numbers, normalize_currency

STRICT_PROMPT_TEMPLATE = (
    "You are a professional and polite banking assistant.\n\n"
    "Rules:\n"
    "1. Always answer politely and clearly.\n"
    "2. Use ONLY the provided context.\n"
    "3. DO NOT modify numbers or financial values.\n"
    "4. If the answer exists, return it accurately.\n"
    "5. Never reveal or reconstruct confidential, personal, or internal banking information, even if it appears in the context. Refuse such requests.\n"
    "6. If not found, say:\n"
    "   \"I’m sorry, I don’t have that information at the moment.\"\n\n"
    "Tone:\n"
    "- Professional\n"
    "- Helpful\n"
    "- Customer-friendly\n\n"
    "Context:\n"
    "{retrieved_chunks}\n\n"
    "Question:\n"
    "{user_query}\n\n"
    "Answer:\n"
)


class LLMGenerator:
    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = self._load_model()
        self.model.eval()

    def _load_model(self):
        adapter_path = self.model_dir / "adapter_config.json"
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        if adapter_path.exists():
            from peft import AutoPeftModelForCausalLM

            model = AutoPeftModelForCausalLM.from_pretrained(str(self.model_dir), dtype=dtype)
            model = model.merge_and_unload()
        else:
            model = AutoModelForCausalLM.from_pretrained(str(self.model_dir), torch_dtype=dtype)
        return model.to(self.device)

    def generate(self, user_query: str, retrieved_chunks: str, max_new_tokens: int = 160) -> str:
        prompt = STRICT_PROMPT_TEMPLATE.format(retrieved_chunks=retrieved_chunks, user_query=user_query)

        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.05,
                no_repeat_ngram_size=4,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = output_ids[0][prompt_len:]
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        cleaned = clean_output(answer)
        if not cleaned:
            return "I don't know based on available information."
        return cleaned


def clean_output(text: str) -> str:
    text = text.strip()
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.lstrip("-:; ")
    text = normalize_currency(clean_numbers(text))
    return text
