"""Shows why the published code never gets a rating from Llama-3.2-3B: with the authors' prompt, the first token the
base model generates is the end-of-text token, so the answer is empty and llm_shaping.py uses its z-score fallback.
Needs the model in home/llama-models/Llama-3.2-3B and a CUDA GPU. Usage: python scripts/check_llama_empty_answer.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["OPENAI_API_KEY"] = "placeholder-not-used"; os.environ["LLM_CHOICE"] = "none"   # import without loading a model
sys.path.insert(0, os.path.join(ROOT, "upstream"))
import torch, llm_shaping as L
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

p = os.path.join(ROOT, "home", "llama-models", "Llama-3.2-3B")
tok = AutoTokenizer.from_pretrained(p)
mdl = AutoModelForCausalLM.from_pretrained(p, device_map="cuda", torch_dtype=torch.float16)
w = [0.1, 0.2, 0.1, 0.15, 0.12] * 4 + [0.1, 0.2, 0.1, 0.15, 3.0]          # one obvious spike at the end
prompt = L._build_prompt(", ".join(f"{z:.2f}" for z in L._normalize_for_prompt(w)))
print("PROMPT END:", repr(prompt[-80:]))
ids = tok(prompt, return_tensors="pt").to("cuda")
out = mdl.generate(**ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
new = out[0, ids["input_ids"].shape[1]:].tolist()
print("NEW TOKEN IDS:", new)
print("NEW TEXT:", repr(tok.decode(new)))
print("end-of-text ids:", tok.eos_token_id, mdl.generation_config.eos_token_id)
pipe = pipeline("text-generation", model=mdl, tokenizer=tok, max_new_tokens=32, temperature=0.0, do_sample=False,
                return_full_text=False)                                     # the authors' generation settings
print("AUTHORS' PIPELINE ANSWER:", repr(pipe(prompt)[0]["generated_text"]))
