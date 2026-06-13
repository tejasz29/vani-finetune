# 🎙️ Vani — Hinglish Fine-tuned LLM

> A fine-tuned Llama 3.2 1B model for Indian Hinglish voice commands, built as the AI layer for [Vani](https://github.com/tejasz29) — an India-first AI voice assistant.

---

## 🤗 Model on HuggingFace

**[eTejas/vani-hinglish-lora](https://huggingface.co/eTejas/vani-hinglish-lora)**

Load it in one line:
```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained("eTejas/vani-hinglish-lora")
```

---

## What is Vani?

Vani (वाणी) is an India-first AI voice assistant designed for Indian homes. Unlike generic assistants, Vani understands natural Hinglish — the way Indians actually speak — not just English commands with an Indian accent.

This repo contains the fine-tuning pipeline that trains Vani's language understanding layer.

---

## Model Details

| Property | Value |
|----------|-------|
| Base model | `unsloth/Llama-3.2-1B-Instruct` |
| Fine-tuning method | QLoRA (4-bit quantization) |
| Training library | Unsloth |
| LoRA rank | 16 |
| Training steps | 500 |
| Dataset size | 75 Hinglish examples |
| Final training loss | 1.33 |
| Hardware | T4 GPU (Google Colab free tier) |

---

## Dataset

Custom Hinglish dataset built specifically for Indian home assistant commands, covering:

- 🏠 Smart home — lights, fan, AC
- ⏰ Alarms & reminders
- 🌤️ Weather queries for Indian cities
- 🎵 Music requests by mood and artist
- 💬 General conversation
- 📰 News & trending topics
- 😤 Emotional / mood-based interactions
- 🔄 Multi-step & follow-up commands

---

## Sample Outputs

**Smart home:**
```
Input:  yaar lights off kar do, so jaana hai
Vani:   Lights off kar diye hai, Good Night!
```

**Alarm:**
```
Input:  mujhe kal 7 baje uthana, important interview hai
Vani:   Kal 7 baje important interview ke liye alarm set kr diya hai
```

**Weather:**
```
Input:  aaj Mumbai mein kaisa mausam hai?
Vani:   Mumbai mein aaj thodi humidity hai, around 32°C.
        Bahar niklo toh paani saath rakhna.
```

**Emotional:**
```
Input:  bahut frustrated hoon aaj yaar
Vani:   Kya hoon hai abhi? Baat karo, main sun raha hoon.
```

---

## Run Inference

```python
from unsloth import FastLanguageModel
from transformers import TextStreamer

model, tokenizer = FastLanguageModel.from_pretrained(
    "eTejas/vani-hinglish-lora",
    max_seq_length = 2048,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)

prompt = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Response:
"""

def ask_vani(command):
    inputs = tokenizer([prompt.format(command)], return_tensors="pt").to("cuda")
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    _ = model.generate(**inputs, streamer=streamer, max_new_tokens=100, temperature=0.7, do_sample=True)

ask_vani("yaar lights off kar do, so jaana hai")
ask_vani("aaj Mumbai mein kaisa mausam hai?")
ask_vani("mujhe kal 7 baje uthana, interview hai")
```

---

## Training Pipeline

```
Base Model (Llama 3.2 1B Instruct)
        ↓
QLoRA adapters attached (r=16)
        ↓
Fine-tuned on Hinglish dataset (500 steps)
        ↓
Loss: 4.1 → 1.33
        ↓
Saved as LoRA adapter (~60MB)
        ↓
Pushed to HuggingFace Hub
```

---

## Roadmap

- [x] v1 — baseline fine-tune on 75 examples
- [ ] v2 — expand dataset to 300+ examples, retrain
- [ ] Integrate with STT (Whisper) + TTS pipeline
- [ ] Deploy as FastAPI inference server
- [ ] Connect to ESP32 hardware (INMP441 mic + MAX98357A amp)
- [ ] Fine-tune on custom Hinglish conversational dataset (AI4Bharat)

---

## Built by

**Tejas Eklare** — [@tejasz29](https://github.com/tejasz29) · [LinkedIn](https://linkedin.com/in/tejas-eklare-236794329)

Part of the Vani project — building India's voice AI.
