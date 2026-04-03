# Banking Assistant Chatbot

A CLI chatbot for NUST Bank customer service, powered by a fine-tuned Phi-3-mini model with a LoRA adapter trained on banking Q&A data.

## Project Structure

```
bank_assistant/
├── model/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── chat_template.jinja
│   ├── tokenizer_config.json
│   └── tokenizer.json
├── src/
│   ├── __init__.py
│   └── inference.py
├── main.py
├── requirements.txt
└── README.md
```

The `model/` folder contains the LoRA adapter weights (`adapter_model.safetensors`, ~48 MB) trained on top of `microsoft/Phi-3-mini-4k-instruct`. The base model is downloaded automatically from HuggingFace on first run and cached locally.

## Requirements

- Python 3.8+
- NVIDIA GPU with CUDA (recommended — CPU works but is very slow)
- ~8 GB free disk space for the base model cache

## Setup

Activate the virtual environment:

```bash
# PowerShell
.\venv\Scripts\Activate.ps1

# Command Prompt
venv\Scripts\activate.bat
```

Install dependencies if needed:

```bash
pip install -r requirements.txt
```

## Running

```bash
python main.py
```

The model loads once at startup. Type your question and press Enter. Type `exit` to quit.

## Example

```
You: Does the mobile banking app support biometric login?