# 🛍️ Assistant Support Client E-commerce — Fine-Tuning de Qwen2.5-1.5B (LoRA, QLoRA & vLLM)

Ce projet présente un pipeline complet de **Fine-Tuning** et d'**optimisation de l'inférence** d'un Large Language Model (**Qwen2.5-1.5B-Instruct**) spécialisé dans le support client e-commerce, réalisé à partir du dataset **Bitext Customer Support**.

---

## 🎯 Objectifs du projet

1. **Préparer et nettoyer** un jeu de données conversationnel métier en conservant les variables dynamiques (`{{Order Number}}`, etc.).
2. **Spécialiser un LLM compact** (`Qwen2.5-1.5B-Instruct`) aux 27 intentions du support client e-commerce via **PEFT (LoRA et QLoRA 4-bit)**.
3. **Évaluer objectivement** les gains du fine-tuning par rapport au modèle initial (*Baseline*) à l'aide de métriques automatiques (**Validation Loss, BLEU, ROUGE, BERTScore**) et d'une **grille d'évaluation humaine**.
4. **Optimiser le déploiement en production** avec **vLLM** (*PagedAttention*, *KV Cache*, *Continuous Batching*) et développer une interface conversationnelle connectée à son API.

---

## 🏗️ Architecture et méthodologie du projet

### **Étape 1 — Exploration des données et preprocessing NLP**
* **1.1 — Audit Exploratoire (EDA) :** Analyse de **26 872 paires** instruction/réponse réparties sur **11 catégories** et **27 intentions** métier.
* **1.2 — Nettoyage et normalisation :** Normalisation Unicode (`NFC`), suppression des espaces superflus et préservation intégrale des *placeholders* métier (`{{Order Number}}`, `{{Refund Amount}}`, etc.).
* **1.3 — Étude de la tokenisation :** Comparaison entre la tokenisation classique par mots et la tokenisation par sous-mots **BPE** de Qwen2.5 (vocabulaire de `151 643` tokens, longueur moyenne de `136` tokens par dialogue).
* **1.4 — Formatage ChatML & Découpage :** Application du *Chat Template* officiel de Qwen2.5 (`<|im_start|>system`, `user`, `assistant`) et découpage stratifié **80 % Train (`21 497`) / 10 % Validation (`2 687`) / 10 % Test (`2 688`)**.

### **Étape 2 — Architecture Transformer et Baseline initiale**
* **2.1 à 2.3 — Fondations théoriques :** Mécanisme de *Self-Attention* ($Q, K, V$), *Multi-Head Attention*, encodage positionnel (*RoPE*), architectures *Decoder-only* et cycle de vie d'un LLM.
* **2.4 — Modèle initial (Baseline) :** Chargement de `Qwen/Qwen2.5-1.5B-Instruct` (1,54 milliard de paramètres), inspection des 28 couches `Qwen2DecoderLayer` et établissement des réponses de référence avant entraînement.

### **Étape 3 — Fine-Tuning avec LoRA (BF16)**
* **3.1 & 3.2 — Principe et hyperparamètres LoRA :** Décomposition de rang faible ($\Delta W = B \cdot A$) avec rang $r = 16$, facteur d'échelle $\alpha = 32$ et *dropout* de `0.05` appliqués aux projections d'attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) et MLP (`gate_proj`, `up_proj`, `down_proj`).
* **3.3 — Configuration PEFT :** Seulement **~1,18 %** des paramètres du modèle sont entraînés.
* **3.4 — Entraînement supervisé (SFT) :** Entraînement sur **10 epochs** (`batch_size=16`, `gradient_accumulation_steps=2`, `lr=2e-4`, scheduler `cosine`). La *Validation Loss* atteint son optimum dès l'**Epoch 3 (`0.5434`)** avant un léger surapprentissage sur les epochs suivantes.
* **3.5 — Sauvegarde et validation :** Exportation des poids optimaux (`checkpoint-2016`) dans `qwen2.5-1.5b-ecommerce-lora` et validation qualitative sur le jeu de test.

### **Étape 4 — Optimisation avec QLoRA (4-bit) et évaluation comparative**
* **4.1 & 4.2 — Quantification :** Formats numériques (`FP32`, `FP16`, `BF16`, `INT4`), quantification **NF4** (*NormalFloat 4-bit*), *Double Quantization* et *Paged Optimizers*.
* **4.3 & 4.4 — Entraînement QLoRA :** Chargement du modèle quantifié via `BitsAndBytesConfig`, entraînement sur 10 epochs et mesure comparative de la consommation VRAM et du temps d'exécution par rapport à LoRA BF16.
* **4.5 — Évaluation quantitative :** Comparaison sur 100 échantillons du jeu de test (*Initial vs LoRA vs QLoRA*) selon les métriques **BLEU**, **ROUGE-1 / ROUGE-2 / ROUGE-L** et **BERTScore F1**.
* **4.6 — Évaluation humaine & Hallucinations :** Analyse qualitative selon 4 critères (pertinence, exactitude, cohérence, ton) et justification du modèle retenu pour la production.

### **Étape 5 — Optimisation avec vLLM et application finale**
* **5.1 — Moteur d'inférence vLLM :** Gestion dynamique de la mémoire par **PagedAttention**, optimisation du **KV Cache** et **Continuous Batching**.
* **5.2 — Déploiement API :** Fusion des adaptateurs finaux avec le modèle de base et exposition d'une API compatible OpenAI via vLLM.
* **5.3 — Benchmark Transformers vs vLLM :** Comparaison de la latence totale, du **TTFT** (*Time To First Token*), du **Throughput** (tokens/s) et de l'empreinte VRAM.
* **5.4 — Application Chatbot :** Interface utilisateur interactive connectée à l'API vLLM pour le support client en temps réel.

---

## 📂 Structure du dépôt

```text
ecommerce-support-llm-finetuning/
├── bitext_qwen_prepared/                # Dataset nettoyé, formaté en ChatML et splitté (80/10/10)
├── qwen2.5-1.5b-ecommerce-lora/         # Adaptateurs LoRA finaux (meilleur checkpoint BF16)
├── qwen2.5-1.5b-ecommerce-qlora/        # Adaptateurs QLoRA finaux (4-bit NF4)
├── src/
│   ├── script.ipynb                     # Notebook principal documenté (Étapes 1 à 4)
│   └── run_step4.py                     # Script autonome d'entraînement QLoRA & évaluation
├── evaluation_predictions_comparison.csv # Prédictions comparatives (Baseline vs LoRA vs QLoRA)
├── requirements.txt                     # Dépendances Python et versions compatibles
└── README.md                            # Documentation complète du projet
```

---

## ⚙️ Installation et utilisation

### 1. Cloner le dépôt et installer les dépendances
```bash
git clone https://github.com/ELMehdi877/ecommerce-support-llm-finetuning.git
cd ecommerce-support-llm-finetuning
pip install -r requirements.txt
```

### 2. Inférence rapide avec le modèle fine-tuné (LoRA)
```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "./qwen2.5-1.5b-ecommerce-lora"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

messages = [
    {"role": "system", "content": "You are a helpful and polite e-commerce customer support assistant."},
    {"role": "user", "content": "I want assistance to swap some items of order {{Order Number}}"}
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=150, temperature=0.3, do_sample=True)

response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response)
```

---

## 🛠️ Stack Technique

* **Modèle :** `Qwen/Qwen2.5-1.5B-Instruct`
* **Dataset :** `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
* **Fine-Tuning & Quantification :** PyTorch, Hugging Face `transformers`, `peft`, `trl` (`SFTTrainer`), `bitsandbytes`
* **Évaluation :** `evaluate`, `sacrebleu`, `rouge-score`, `bert-score`
* **Inférence & Déploiement :** `vLLM`