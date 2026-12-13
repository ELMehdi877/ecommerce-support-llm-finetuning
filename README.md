# 🛍️ Assistant Support Client E-commerce — Fine-Tuning de Qwen2.5-1.5B (LoRA, QLoRA & vLLM)

Ce projet présente un pipeline complet de **Fine-Tuning** et d'**optimisation de l'inférence** d'un Large Language Model (**Qwen2.5-1.5B-Instruct**) spécialisé dans le support client e-commerce, réalisé à partir du dataset **Bitext Customer Support**.

---

## 🎯 Objectifs du projet

1. **Préparer et nettoyer** un jeu de données conversationnel métier en conservant les variables dynamiques (`{{Order Number}}`, etc.).
2. **Spécialiser un LLM compact** (`Qwen2.5-1.5B-Instruct`) aux 27 intentions du support client e-commerce via **PEFT (LoRA et QLoRA 4-bit)**.
3. **Évaluer objectivement** les gains du fine-tuning par rapport au modèle initial (*Baseline*) à l'aide de métriques automatiques (**Validation Loss, BLEU, ROUGE, BERTScore**) et d'une **grille d'évaluation humaine**.
4. **Optimiser le déploiement en production** avec **vLLM** (*PagedAttention*, *KV Cache*, *Continuous Batching*) et développer une interface conversationnelle connectée à son API.

---

## 📊 Résultats Clés & Benchmarks

### 1. Évaluation du Fine-Tuning (100 échantillons du jeu de test)

| Modèle | Pic VRAM | Meilleure Val Loss | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Score Humain (/5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-1.5B Initial (Baseline)** | — | — | 7.18 | 35.99 | 10.17 | 20.76 | 86.53 | 2.80 / 5 |
| **Qwen2.5-1.5B + LoRA (BF16)** | — | 0.5434 (Ep. 3) | 27.28 | 55.22 | 28.53 | 39.64 | 91.53 | 4.78 / 5 |
| **Qwen2.5-1.5B + QLoRA (4-bit NF4)** | **5.08 Go** | **0.5449 (Ep. 4)** | **28.43** | **56.10** | **29.93** | **40.78** | **91.82** | **4.90 / 5** |

* **Modèle final retenu :** **Qwen2.5-1.5B + QLoRA (checkpoint-2688)** pour sa supériorité sur toutes les métriques automatiques et humaines, sa préservation stricte des *placeholders* métier et son empreinte mémoire minimale (`5.08 Go VRAM`).

### 2. Benchmark d'Inférence : Hugging Face Transformers vs vLLM (20 requêtes simultanées)

| Moteur d'inférence | Temps total 20 req (s) | TTFT (ms) | Throughput (tokens/s) | VRAM réservée (Go) | Gain de vitesse |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hugging Face Transformers (BF16)** | 67.28 s | 38.69 ms | 35.66 tok/s | 2.90 Go | 1× (Référence) |
| **vLLM (PagedAttention + Batching)** | **3.95 s** | **29.27 ms** | **598.50 tok/s** | 16.47 Go* | **17.0× plus rapide** |

*\*Inclut `2.97 Go` pour les poids du modèle et `12.86 Go` pré-alloués dynamiquement pour le KV Cache PagedAttention (capacité jusqu'à 458 requêtes concurrentes).*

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
* **4.3 & 4.4 — Entraînement QLoRA :** Chargement du modèle quantifié via `BitsAndBytesConfig` (`4-bit NF4`), entraînement sur 10 epochs (optimum atteint à l'**Epoch 4** avec `Val Loss = 0.5449` et **5.08 Go VRAM**).
* **4.5 — Évaluation quantitative :** Comparaison sur 100 échantillons du jeu de test (*Initial vs LoRA vs QLoRA*) selon les métriques **BLEU**, **ROUGE-1 / ROUGE-2 / ROUGE-L** et **BERTScore F1**.
* **4.6 — Évaluation humaine & Hallucinations :** Grille d'évaluation qualitative (pertinence, exactitude métier, cohérence, absence d'hallucinations), élimination des faux positifs de refus et justification du choix final de **QLoRA**.

### **Étape 5 — Optimisation avec vLLM et application finale**
* **5.1 — Moteur d'inférence vLLM :** Gestion dynamique de la mémoire par **PagedAttention** (élimination de la fragmentation mémoire via des blocs non contigus), optimisation du **KV Cache** et **Continuous Batching** (insertion dynamique des nouvelles requêtes à chaque itération sans attendre la fin du batch complet).
* **5.2 — Fusion & Déploiement API :** Fusion des poids QLoRA avec `Qwen2.5-1.5B-Instruct` (`src/merge_model.py`) et exposition d'un serveur API compatible OpenAI via vLLM (`port 8000`).
* **5.3 — Benchmark Transformers vs vLLM :** Mesure comparative en processus isolés (`src/benchmark_vllm_vs_hf.py`) démontrant un gain de **17× en latence totale** et **16.8× en débit (tokens/s)**.
* **5.4 — Application Chatbot :** Interface conversationnelle interactive **Gradio** (`src/app.py`) connectée en streaming à l'API vLLM pour le support client en temps réel.

---

## 📂 Structure du dépôt

```text
ecommerce-support-llm-finetuning/
├── bitext_qwen_prepared/                 # Dataset nettoyé, formaté en ChatML et splitté (80/10/10)
├── qwen2.5-1.5b-ecommerce-lora/          # Adaptateurs LoRA finaux (meilleur checkpoint BF16)
├── qwen2.5-1.5b-ecommerce-qlora/         # Adaptateurs QLoRA finaux retenus (4-bit NF4)
├── src/
│   ├── script.ipynb                      # Notebook principal documenté (Étapes 1 à 5)
│   ├── run_step4.py                      # Script autonome d'entraînement QLoRA & évaluation
│   ├── merge_model.py                    # Script de fusion QLoRA + Qwen2.5-1.5B-Instruct
│   ├── benchmark_vllm_vs_hf.py           # Benchmark comparatif isolé Transformers vs vLLM
│   ├── app.py                            # Interface Chatbot Gradio connectée à l'API vLLM
│   └── step4_logs.txt                    # Journaux complets d'entraînement et d'évaluation
├── evaluation_predictions_comparison.csv # Prédictions comparatives (Baseline vs LoRA vs QLoRA)
├── benchmark_vllm_vs_hf.csv              # Résultats chiffrés du benchmark vLLM vs Transformers
├── requirements.txt                      # Dépendances Python et versions compatibles
└── README.md                             # Documentation complète du projet
```

---

## ⚙️ Installation et utilisation

### 1. Cloner le dépôt et installer les dépendances
```bash
git clone https://github.com/ELMehdi877/ecommerce-support-llm-finetuning.git
cd ecommerce-support-llm-finetuning
pip install -r requirements.txt
pip install vllm gradio openai
```

### 2. Fusionner le modèle QLoRA et déployer le serveur vLLM + Chatbot
```bash
cd src

# 1. Fusionner l'adaptateur QLoRA avec le modèle de base
python3 merge_model.py

# 2. Lancer le serveur API vLLM (compatible OpenAI) en arrière-plan
nohup python3 -m vllm.entrypoints.openai.api_server \
  --model ../qwen2.5-1.5b-ecommerce-merged \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.35 \
  --max-model-len 1024 \
  --enforce-eager \
  --port 8000 > vllm_server.log 2>&1 &

# 3. Lancer l'interface utilisateur Chatbot Gradio
python3 app.py
```

---

## 🛠️ Stack Technique

* **Modèle :** `Qwen/Qwen2.5-1.5B-Instruct`
* **Dataset :** `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
* **Fine-Tuning & Quantification :** PyTorch, Hugging Face `transformers`, `peft`, `trl` (`SFTTrainer`), `bitsandbytes`
* **Évaluation :** `evaluate`, `sacrebleu`, `rouge-score`, `bert-score`
* **Inférence & Application :** `vLLM`, `OpenAI Python SDK`, `Gradio`