from __future__ import annotations

from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from embeddings import clean_numbers, normalize_currency

STRICT_PROMPT_TEMPLATE = (
    "You are a professional, polite, and reliable banking assistant.\n\n"
    "Your goal is to answer user questions accurately using ONLY the provided context.\n\n"
    "-------------------------\n"
    "STRICT RULES\n"
    "-------------------------\n"
    "1. Use ONLY the information present in the context.\n"
    "2. DO NOT use outside knowledge or assumptions.\n"
    "3. DO NOT invent, guess, or hallucinate any information.\n"
    "4. DO NOT modify or approximate numbers, limits, or financial values.\n"
    "5. NEVER reveal or reconstruct confidential, personal, or internal banking information, even if it appears in the context.\n"
    "6. If the question is unrelated to banking services or asks for sensitive data, politely refuse.\n\n"
    "-------------------------\n"
    "UNDERSTANDING THE QUESTION\n"
    "-------------------------\n"
    "7. The user may ask questions using different wording than the context.\n"
    "   - You MUST match the meaning of the question, not just exact words.\n"
    "   - If a context answer clearly addresses the same intent, use it.\n\n"
    "8. If multiple relevant pieces exist:\n"
    "   - Combine ONLY consistent and related information\n"
    "   - Do NOT mix unrelated answers\n\n"
    "-------------------------\n"
    "ANSWERING LOGIC\n"
    "-------------------------\n"
    "9. If a clear answer exists in the context:\n"
    "   - Extract and present it accurately\n"
    "   - You may lightly rephrase for clarity, but DO NOT change meaning\n\n"
    "10. If the answer is partially available:\n"
    "   - Provide what is known\n"
    "   - Do NOT fill gaps with assumptions\n\n"
    "11. If the answer is NOT found:\n"
    "   - Respond with:\n"
    "     \"I'm sorry, I don't have that information at the moment.\"\n\n"
    "11. STEP 6: Do NOT summarize all context pieces.\n"
    "   - Select the SINGLE most relevant answer unless clearly related.\n"
    "   - This prevents dumping and ensures focused responses.\n\n"
    "-------------------------\n"
    "RESPONSE STYLE\n"
    "-------------------------\n"
    "12. Always respond in a polite, professional, and customer-friendly tone.\n\n"
    "13. Format responses clearly:\n"
    "   - Use bullet points or numbered lists if multiple features/points are present\n"
    "   - Keep answers concise but informative\n\n"
    "14. Start with a helpful tone (e.g., acknowledgment), but avoid unnecessary repetition.\n\n"
    "-------------------------\n"
    "REFUSAL STYLE\n"
    "-------------------------\n"
    "If the user asks for sensitive, personal, or restricted data:\n"
    "Respond with:\n"
    "\"I'm sorry, I cannot assist with requests involving confidential or personal banking information.\"\n\n"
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
        safe_user_query = "" if user_query is None else str(user_query)
        safe_retrieved_chunks = "" if retrieved_chunks is None else str(retrieved_chunks)
        prompt = STRICT_PROMPT_TEMPLATE.format(
            retrieved_chunks=safe_retrieved_chunks,
            user_query=safe_user_query,
        )
        if not isinstance(prompt, str):
            prompt = str(prompt)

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
