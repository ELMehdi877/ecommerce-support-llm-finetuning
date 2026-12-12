import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "../qwen2.5-1.5b-ecommerce-qlora"
MERGED_SAVE_PATH = "../qwen2.5-1.5b-ecommerce-merged"

print("1. Chargement du modèle de base en BF16...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

print("2. Chargement de l'adaptateur QLoRA...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

print("3. Fusion des poids (merge_and_unload)...")
merged_model = model.merge_and_unload()

print(f"4. Sauvegarde du modèle fusionné dans {MERGED_SAVE_PATH}...")
merged_model.save_pretrained(MERGED_SAVE_PATH, safe_serialization=True)
tokenizer.save_pretrained(MERGED_SAVE_PATH)

print("Fusion terminée avec succès ! Prêt pour vLLM.")