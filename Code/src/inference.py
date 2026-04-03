import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / "model"

def _get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Capability: {torch.cuda.get_device_capability(0)}")
        return device
    else:
        print("⚠ CUDA not available. Using CPU (inference will be slow)")
        return torch.device("cpu")

DEVICE = _get_device()

GENERATION_CONFIG = {
    "max_new_tokens": 150,
    "do_sample": False,
    "repetition_penalty": 1.1,
    "no_repeat_ngram_size": 3,
}

# words we check for to make sure the question is banking related
_BANKING_KEYWORDS = {
    "bank", "account", "balance", "transfer", "loan", "credit", "debit",
    "card", "atm", "deposit", "withdraw", "withdrawal", "payment", "transaction",
    "interest", "savings", "mortgage", "finance", "money", "fund", "investment",
    "nust", "mobile", "app", "banking", "pin", "password", "login", "otp",
    "statement", "branch", "swift", "iban", "fee", "charge", "limit", "currency",
    "exchange", "cheque", "check", "wire", "remittance", "insurance", "profit",
    "rate", "open", "close", "activate", "block", "unblock", "update", "register",
    "biometric", "fingerprint", "facial", "wallet", "beneficiary", "standing",
    "order", "overdraft", "fixed", "current", "joint", "online", "internet",
}

OFF_TOPIC_REPLY = (
    "I'm sorry, I can only answer questions about NUST Bank services. "
    "Feel free to ask me about accounts, transfers, loans, the mobile app, or any other banking topic!"
)

SYSTEM_PROMPT = (
    "You are a helpful banking assistant for NUST Bank. "
    "Answer only questions about NUST Bank products, mobile banking app, and account services. "
    "Write your answer as clear, flowing sentences in a single paragraph. "
    "Do not use bullet points, dashes, or numbered lists. "
    "If the question is unrelated to banking, politely say: "
    "'I'm sorry, I can only answer questions about NUST Bank services.'"
)


def _is_banking_question(question: str) -> bool:
    words = question.lower().split()
    return any(word.strip("?.,!'\"") in _BANKING_KEYWORDS for word in words)


class BankingAssistant:

    def __init__(self):
        print(f"\n{'='*70}")
        print(f"Loading Banking Assistant Model")
        print(f"{'='*70}")
        print(f"Model path: {MODEL_PATH}")
        print(f"Device: {DEVICE}")
        print(f"{'='*70}\n")

        try:
            print("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            print("✓ Tokenizer loaded")

            print("Loading model...")
            config_path = MODEL_PATH / "adapter_config.json"
            if config_path.exists():
                print("  Detected LoRA adapter. Loading base model with adapter...\n")
                try:
                    from peft import AutoPeftModelForCausalLM
                except ImportError:
                    raise ImportError("LoRA models require 'peft' library. Install with: pip install peft")

                with open(config_path, 'r') as f:
                    adapter_config = json.load(f)
                base_model_name = adapter_config.get("base_model_name_or_path", "microsoft/Phi-3-mini-4k-instruct")
                print(f"Base model: {base_model_name}")
                print(f"LoRA rank: {adapter_config.get('r', 'unknown')}")
                print(f"LoRA alpha: {adapter_config.get('lora_alpha', 'unknown')}\n")
                print("Downloading and loading base model...")
                print("(This may take a few minutes on first run)\n")

                self.model = AutoPeftModelForCausalLM.from_pretrained(
                    str(MODEL_PATH),
                    dtype=torch.float16,
                )
                self.model = self.model.merge_and_unload()
                self.model = self.model.to(DEVICE)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(MODEL_PATH),
                    torch_dtype=torch.float16,
                )
                self.model = self.model.to(DEVICE)

            self.model.eval()
            print("✓ Model loaded successfully!")
            print(f"{'='*70}\n")

        except Exception as e:
            print(f"\n✗ Error loading model: {str(e)}")
            print(f"  Model folder: {MODEL_PATH}")
            raise

    def generate_answer(self, question: str) -> str:
        if not _is_banking_question(question):
            return OFF_TOPIC_REPLY

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": question},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        encoded = self.tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=4096)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        model_device = next(self.model.parameters()).device
        input_ids = input_ids.to(model_device)
        attention_mask = attention_mask.to(model_device)
        prompt_len = input_ids.shape[1]
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}

        # include the Phi-3 chat end token so the model stops cleanly
        end_token_id = self.tokenizer.convert_tokens_to_ids("<|end|>")
        eos_ids = [self.tokenizer.eos_token_id]
        if isinstance(end_token_id, int) and end_token_id != self.tokenizer.eos_token_id:
            eos_ids.append(end_token_id)

        try:
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    **GENERATION_CONFIG,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=eos_ids,
                )
        except RuntimeError as e:
            if "nan" in str(e).lower() or "inf" in str(e).lower():
                print("  ⚠ Using fallback generation settings...")
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=eos_ids,
                )
            else:
                raise

        new_tokens = output_ids[0][prompt_len:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        lines = [line.lstrip("- ").strip() for line in answer.splitlines() if line.strip()]
        answer = " ".join(lines)

        return answer


_assistant = None


def get_assistant() -> BankingAssistant:
    global _assistant
    if _assistant is None:
        _assistant = BankingAssistant()
    return _assistant


def reset_assistant():
    global _assistant
    if _assistant is not None:
        del _assistant
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    _assistant = None


def generate_answer(question: str) -> str:
    assistant = get_assistant()
    return assistant.generate_answer(question)
