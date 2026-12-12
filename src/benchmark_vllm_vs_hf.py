import json
import subprocess
import sys
import time
from threading import Thread
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_PATH = "../qwen2.5-1.5b-ecommerce-merged"
SYSTEM_PROMPT = "You are a helpful and polite e-commerce customer support assistant."

TEST_PROMPTS = [
    "I want to cancel my order {{Order Number}} immediately.",
    "Where is my package? Tracking shows no update for 3 days.",
    "How can I get a refund for a damaged item I received?",
    "I need to change the shipping address for order {{Order Number}}.",
    "What payment methods do you accept on your website?",
    "I forgot my account password and cannot log in.",
    "Can I swap an item in my existing order for a different size?",
    "How long does standard delivery take?",
    "I was charged twice for my last purchase, please help!",
    "How do I download the invoice for order {{Order Number}}?",
    "I want to unsubscribe from your promotional newsletter.",
    "How can I upgrade my account to Gold status?",
    "Do you ship internationally and what are the fees?",
    "My discount code is not working at checkout.",
    "How do I delete my customer account permanently?",
    "Can I speak to a human customer service agent?",
    "What is your return policy for electronics?",
    "The item I ordered arrived in the wrong color.",
    "How do I add a new delivery address to my profile?",
    "Is there a cancellation fee if I cancel before shipping?"
]

def get_formatted_prompts():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompts = []
    for p in TEST_PROMPTS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": p}
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    return tokenizer, prompts

def run_hf():
    tokenizer, formatted_prompts = get_formatted_prompts()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    hf_model.eval()

    # Warmup
    w_in = tokenizer(formatted_prompts[0], return_tensors="pt").to("cuda")
    with torch.no_grad():
        _ = hf_model.generate(**w_in, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)

    # TTFT via streaming
    inputs_first = tokenizer(formatted_prompts[0], return_tensors="pt").to("cuda")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **inputs_first,
        streamer=streamer,
        max_new_tokens=150,
        temperature=0.1,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    t0_ttft = time.perf_counter()
    thread = Thread(target=hf_model.generate, kwargs=gen_kwargs)
    thread.start()
    hf_ttft = 0.0
    for _ in streamer:
        hf_ttft = (time.perf_counter() - t0_ttft) * 1000
        break
    thread.join()

    # Temps total et Throughput sur 20 requêtes
    hf_total_tokens = 0
    t0_hf = time.perf_counter()
    for prompt in formatted_prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = hf_model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        hf_total_tokens += outputs[0].shape[0] - inputs["input_ids"].shape[1]

    hf_total_time = time.perf_counter() - t0_hf
    hf_throughput = hf_total_tokens / hf_total_time
    hf_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    res = {
        "Moteur d'inférence": "Hugging Face Transformers (BF16)",
        "Temps total 20 req (s)": round(hf_total_time, 2),
        "TTFT (ms)": round(hf_ttft, 2),
        "Throughput (tokens/s)": round(hf_throughput, 2),
        "VRAM utilisée (Go)": round(hf_vram_gb, 2)
    }
    with open("/tmp/hf_bench.json", "w") as f:
        json.dump(res, f)

def run_vllm():
    from vllm import LLM, SamplingParams
    _, formatted_prompts = get_formatted_prompts()

    llm = LLM(
        model=MODEL_PATH,
        dtype="bfloat16",
        gpu_memory_utilization=0.35,
        max_model_len=1024,
        enforce_eager=True
    )

    sampling_params = SamplingParams(temperature=0.1, max_tokens=150)

    # Warmup
    _ = llm.generate([formatted_prompts[0]], sampling_params, use_tqdm=False)

    # TTFT sur 1 token
    t0_ttft = time.perf_counter()
    _ = llm.generate([formatted_prompts[0]], SamplingParams(temperature=0.1, max_tokens=1), use_tqdm=False)
    vllm_ttft = (time.perf_counter() - t0_ttft) * 1000

    # Temps total et Throughput sur 20 requêtes en Continuous Batching
    t0_vllm = time.perf_counter()
    vllm_outputs = llm.generate(formatted_prompts, sampling_params, use_tqdm=False)
    vllm_total_time = time.perf_counter() - t0_vllm

    vllm_total_tokens = sum(len(out.outputs[0].token_ids) for out in vllm_outputs)
    vllm_throughput = vllm_total_tokens / vllm_total_time

    # Mesure VRAM GPU réelle utilisée via nvidia-smi
    smi_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,nounits,noheader"]
    ).decode().strip().splitlines()[0]
    vllm_vram_gb = float(smi_out) / 1024.0

    res = {
        "Moteur d'inférence": "vLLM (PagedAttention + Batching)",
        "Temps total 20 req (s)": round(vllm_total_time, 2),
        "TTFT (ms)": round(vllm_ttft, 2),
        "Throughput (tokens/s)": round(vllm_throughput, 2),
        "VRAM utilisée (Go)": round(vllm_vram_gb, 2)
    }
    with open("/tmp/vllm_bench.json", "w") as f:
        json.dump(res, f)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "hf":
        run_hf()
    elif len(sys.argv) > 1 and sys.argv[1] == "vllm":
        run_vllm()
    else:
        print("=== 1/2 : Exécution Benchmark Hugging Face Transformers (processus isolé) ===")
        subprocess.run([sys.executable, __file__, "hf"], check=True)

        print("\n=== 2/2 : Exécution Benchmark vLLM (processus isolé) ===")
        subprocess.run([sys.executable, __file__, "vllm"], check=True)

        hf_res = json.load(open("/tmp/hf_bench.json"))
        vllm_res = json.load(open("/tmp/vllm_bench.json"))
        df = pd.DataFrame([hf_res, vllm_res])

        print("\n=== RÉSULTATS BENCHMARK : TRANSFORMERS VS vLLM ===")
        print(df.to_string(index=False))
        df.to_csv("../benchmark_vllm_vs_hf.csv", index=False)
