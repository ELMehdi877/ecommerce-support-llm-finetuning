import gc
import json
import time
import evaluate
import pandas as pd
import torch
from datasets import load_from_disk
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# --- 4.1 : Chargement en 4-bit (QLoRA) ---
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

qlora_base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
)

qlora_base_model = prepare_model_for_kbit_training(qlora_base_model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

qlora_model = get_peft_model(qlora_base_model, lora_config)
qlora_model.print_trainable_parameters()

vram_loaded = torch.cuda.max_memory_allocated() / (1024 ** 3)
print(f"VRAM utilisée après chargement QLoRA 4-bit : {vram_loaded:.2f} Go")

# --- 4.2 : Entraînement QLoRA (10 epochs) ---
dataset_splits = load_from_disk("../bitext_qwen_prepared")
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

qlora_sft_config = SFTConfig(
    output_dir="../qwen2.5-1.5b-ecommerce-qlora-checkpoints",
    dataset_text_field="text",
    max_length=512,
    num_train_epochs=10,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=100,
    bf16=use_bf16,
    fp16=not use_bf16,
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="none"
)

qlora_trainer = SFTTrainer(
    model=qlora_model,
    args=qlora_sft_config,
    train_dataset=dataset_splits["train"],
    eval_dataset=dataset_splits["validation"],
    processing_class=tokenizer
)

start_time = time.time()
qlora_train_result = qlora_trainer.train()
qlora_train_duration = time.time() - start_time

vram_peak_train = torch.cuda.max_memory_allocated() / (1024 ** 3)

QLORA_SAVE_PATH = "../qwen2.5-1.5b-ecommerce-qlora"
qlora_trainer.model.save_pretrained(QLORA_SAVE_PATH)
tokenizer.save_pretrained(QLORA_SAVE_PATH)

print("\n=== BILAN ENTRAÎNEMENT QLORA ===")
print(f"Temps total (10 epochs) : {qlora_train_duration / 60:.2f} minutes")
print(f"Pic mémoire VRAM max    : {vram_peak_train:.2f} Go")
print(f"Meilleure Val Loss      : {qlora_trainer.state.best_metric:.4f} ({qlora_trainer.state.best_model_checkpoint})")

# --- 4.3 : Historique des pertes ---
qlora_log_history = pd.DataFrame(qlora_trainer.state.log_history)
qlora_eval_logs = qlora_log_history[qlora_log_history["eval_loss"].notna()][["epoch", "step", "eval_loss"]]
print("\n=== RÉSUMÉ VALIDATION LOSS QLORA PAR EPOCH ===")
print(qlora_eval_logs.to_string(index=False))

# --- 4.4 : Évaluation comparative (Initial vs LoRA vs QLoRA) ---
EVAL_SAMPLES = 100
test_subset = dataset_splits["test"].select(range(EVAL_SAMPLES))
questions = list(test_subset["instruction"])
references = list(test_subset["response"])

SYSTEM_PROMPT = "You are a helpful and polite e-commerce customer support assistant."

def generate_batch_predictions(eval_model, eval_tokenizer, prompts_list):
    eval_model.eval()
    preds = []
    for q in prompts_list:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q}
        ]
        prompt = eval_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = eval_tokenizer(prompt, return_tensors="pt").to(eval_model.device)
        with torch.no_grad():
            outputs = eval_model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.1,
                do_sample=True,
                pad_token_id=eval_tokenizer.eos_token_id
            )
        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        preds.append(eval_tokenizer.decode(gen_ids, skip_special_tokens=True))
    return preds

print("\nGénération des prédictions : QLoRA...")
preds_qlora = generate_batch_predictions(qlora_trainer.model, tokenizer, questions)

del qlora_trainer, qlora_model, qlora_base_model
gc.collect()
torch.cuda.empty_cache()

print("Génération des prédictions : Modèle Initial (Baseline)...")
base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
preds_baseline = generate_batch_predictions(base_model, tokenizer, questions)

print("Génération des prédictions : LoRA (Étape 3)...")
lora_model = PeftModel.from_pretrained(base_model, "../qwen2.5-1.5b-ecommerce-lora")
preds_lora = generate_batch_predictions(lora_model, tokenizer, questions)

results_df = pd.DataFrame({
    "intent": list(test_subset["intent"]),
    "instruction": questions,
    "reference": references,
    "pred_baseline": preds_baseline,
    "pred_lora": preds_lora,
    "pred_qlora": preds_qlora
})
results_df.to_csv("../evaluation_predictions_comparison.csv", index=False)

bleu_metric = evaluate.load("sacrebleu")
rouge_metric = evaluate.load("rouge")
bertscore_metric = evaluate.load("bertscore")

def compute_all_metrics(predictions, refs, model_name):
    bleu_res = bleu_metric.compute(predictions=predictions, references=[[r] for r in refs])
    rouge_res = rouge_metric.compute(predictions=predictions, references=refs)
    bert_res = bertscore_metric.compute(predictions=predictions, references=refs, lang="en", device="cuda")
    return {
        "Modèle": model_name,
        "BLEU": round(bleu_res["score"], 2),
        "ROUGE-1": round(rouge_res["rouge1"] * 100, 2),
        "ROUGE-2": round(rouge_res["rouge2"] * 100, 2),
        "ROUGE-L": round(rouge_res["rougeL"] * 100, 2),
        "BERTScore F1": round(sum(bert_res["f1"]) / len(bert_res["f1"]) * 100, 2)
    }

metrics_table = pd.DataFrame([
    compute_all_metrics(preds_baseline, references, "1. Qwen2.5-1.5B Initial (Baseline)"),
    compute_all_metrics(preds_lora, references, "2. Qwen2.5-1.5B + LoRA (BF16)"),
    compute_all_metrics(preds_qlora, references, "3. Qwen2.5-1.5B + QLoRA (4-bit NF4)")
])

print("\n=== TABLEAU COMPARATIF DES PERFORMANCES (100 EXEMPLES TEST) ===")
print(metrics_table.to_string(index=False))

# --- 4.5 : Affichage des 5 exemples pour l'évaluation humaine ---
for idx in [0, 5, 12, 25, 40]:
    row = results_df.iloc[idx]
    print(f"\n{'='*80}")
    print(f"CAS #{idx+1} | Intention : {row['intent']}")
    print(f"Client            : {row['instruction']}")
    print(f"Référence attendue: {row['reference']}")
    print("---")
    print(f"[Baseline]        : {row['pred_baseline']}")
    print(f"[LoRA]            : {row['pred_lora']}")
    print(f"[QLoRA]           : {row['pred_qlora']}")
