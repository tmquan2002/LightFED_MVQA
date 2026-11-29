import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import gc
import re
import time
import torch
import random
import warnings
import faiss
import numpy as np
from datasets import load_dataset, Dataset, concatenate_datasets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, get_peft_model_state_dict
from sklearn.metrics import f1_score
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import open_clip

# ---------------------------------------------------------------------------
# BASELINE: Federated Learning with Multimodal LLM (Qwen2-VL) + Multimodal RAG
# ---------------------------------------------------------------------------
# Features:
#   - Model    : Qwen2-VL-2B-Instruct (fast, recommended) or Qwen2-VL-7B-Instruct
#   - RAG      : BiomedCLIP / FAISS retrieval for fair apples-to-apples comparison vs LightFED SLM
#   - Input    : image + retrieved clinical cases + question directly to the multimodal model
#   - Post-proc: Cleans conversational boilerplate for concise SLAKE open-ended evaluation
#   - Speed    : Bounded vision tokens (max_pixels = 512*28*28) for 3-4x faster attention
#   - Output   : JSON key "Baseline (Fed+Qwen2VL+RAG)"
# ---------------------------------------------------------------------------


# --- src/data_processing/data_splitter.py ---
class FederatedDataSplitter:
    @staticmethod
    def is_closed_ended(item) -> bool:
        if 'answer_type' in item and item['answer_type'] is not None:
            return str(item['answer_type']).upper().strip() == 'CLOSED'
        ans = str(item.get('answer', '')).lower().strip()
        return ans in ['yes', 'no'] or len(ans.split()) <= 2

    def __init__(self, dataset: Dataset, num_clients: int = 2, seed: int = None,
                 question_type: str = "all", max_samples: int = None):
        self.num_clients = num_clients
        self.seed        = seed
        self.max_samples = max_samples

        filtered_dataset = dataset
        if question_type in ["closed", "open"]:
            indices = []
            for idx, item in enumerate(dataset):
                is_closed = self.is_closed_ended(item)
                if question_type == "closed" and is_closed:
                    indices.append(idx)
                elif question_type == "open" and not is_closed:
                    indices.append(idx)
            filtered_dataset = dataset.select(indices)
            print(f"[DataSplitter] Filtered dataset to {question_type} questions: "
                  f"{len(dataset)} -> {len(filtered_dataset)} samples.")

        self.dataset = filtered_dataset

    def split_iid(self):
        shuffle_seed     = random.randint(0, 1000000) if self.seed is None else self.seed
        shuffled_dataset = self.dataset.shuffle(seed=shuffle_seed)
        split_size       = len(shuffled_dataset) // self.num_clients
        print(f"[DataSplitter] IID split with seed {shuffle_seed}")

        client_datasets = []
        for i in range(self.num_clients):
            start_idx = i * split_size
            end_idx   = len(shuffled_dataset) if i == self.num_clients - 1 else (i + 1) * split_size
            client_ds = shuffled_dataset.select(range(start_idx, end_idx))

            if self.max_samples is not None:
                client_ds = client_ds.select(range(min(self.max_samples, len(client_ds))))
                print(f"[DataSplitter] Limited Hospital {i+1} to {len(client_ds)} samples.")

            client_datasets.append(client_ds)
        return client_datasets

    def split_non_iid(self, alpha: float = 0.5):
        dirichlet_seed = random.randint(0, 1000000) if self.seed is None else self.seed
        np.random.seed(dirichlet_seed)
        print(f"[DataSplitter] Non-IID split with seed {dirichlet_seed}")

        num_classes    = 5
        answers        = [str(ans).lower().strip() for ans in self.dataset['answer']]
        classes        = np.array([hash(ans) % num_classes for ans in answers])
        class_indices  = {c: np.where(classes == c)[0] for c in range(num_classes)}
        client_indices = [[] for _ in range(self.num_clients)]

        for c in range(num_classes):
            idx = class_indices[c]
            np.random.shuffle(idx)
            if len(idx) == 0:
                continue
            proportions  = np.random.dirichlet(np.repeat(alpha, self.num_clients))
            proportions  = proportions / proportions.sum()
            split_points = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
            idx_splits   = np.split(idx, split_points)
            for i in range(self.num_clients):
                client_indices[i].extend(idx_splits[i].tolist())

        client_datasets = []
        for i, indices in enumerate(client_indices):
            np.random.shuffle(indices)
            if len(indices) == 0:
                indices = [np.random.randint(0, len(self.dataset))]
            client_ds = self.dataset.select(indices)

            if self.max_samples is not None:
                client_ds = client_ds.select(range(min(self.max_samples, len(client_ds))))

            client_datasets.append(client_ds)

        print(f"[DataSplitter] Non-IID split done (alpha={alpha}).")
        for i, ds in enumerate(client_datasets):
            print(f"  Hospital {i+1}: {len(ds)} samples (max_samples={self.max_samples}).")
        return client_datasets


# --- src/federated/server.py ---
class FederatedServer:
    def __init__(self):
        self.global_weights = None
        print("\n[Server] Central server initialized")

    def aggregate_weights(self, client_weights_list, client_sizes=None):
        print("\n[Server] Merging weights with FedAvg...")
        if client_sizes is not None:
            total_samples = sum(client_sizes)
            weights = [size / total_samples for size in client_sizes]
        else:
            weights = [1.0 / len(client_weights_list)] * len(client_weights_list)

        keys = client_weights_list[0].keys()
        averaged_weights = {}
        for key in keys:
            tensors          = [w[key] for w in client_weights_list]
            weighted_tensors = [t.to(torch.float32) * w for t, w in zip(tensors, weights)]
            avg_tensor       = torch.stack(weighted_tensors).sum(dim=0)
            averaged_weights[key] = avg_tensor.to(tensors[0].dtype)

        self.global_weights = averaged_weights
        print("[Server] Global Model updated successfully")
        return self.global_weights


# --- src/evaluation/metrics.py ---
class MedVQAEvaluator:
    def __init__(self):
        pass

    def evaluate_closed_ended(self, preds, refs):
        cleaned_preds = [str(p).lower().strip() for p in preds]
        cleaned_refs  = [str(r).lower().strip() for r in refs]

        correct      = 0
        mapped_preds = []
        for p, r in zip(cleaned_preds, cleaned_refs):
            if r in p or p in r:
                correct += 1
                mapped_preds.append(r)
            else:
                mapped_preds.append(p)

        accuracy = correct / len(refs) if refs else 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f1 = f1_score(cleaned_refs, mapped_preds, average='macro', zero_division=0)

        return {"Accuracy": accuracy, "F1-Score": f1}

    def evaluate_open_ended(self, preds, refs):
        cleaned_preds  = [str(p).lower().strip() for p in preds]
        cleaned_refs   = [str(r).lower().strip() for r in refs]
        bleu_scores    = []
        rouge_l_scores = []

        for p, r in zip(cleaned_preds, cleaned_refs):
            p_tokens = p.split()
            r_tokens = r.split()

            if not r_tokens or not p_tokens:
                bleu_scores.append(0.0)
                rouge_l_scores.append(0.0)
                continue

            common_tokens = set(p_tokens).intersection(set(r_tokens))
            precision     = len(common_tokens) / len(p_tokens)
            recall        = len(common_tokens) / len(r_tokens)

            if precision + recall == 0:
                bleu, rouge = 0.0, 0.0
            else:
                brevity_penalty = 1.0 if len(p_tokens) > len(r_tokens) else np.exp(1 - len(r_tokens) / len(p_tokens))
                bleu  = brevity_penalty * precision
                rouge = recall

            bleu_scores.append(bleu)
            rouge_l_scores.append(rouge)

        avg_bleu    = np.mean(bleu_scores)    if bleu_scores    else 0.0
        avg_rouge_l = np.mean(rouge_l_scores) if rouge_l_scores else 0.0

        return {"BLEU": avg_bleu, "ROUGE-L": avg_rouge_l}


# --- src/rag_system/vector_db.py ---
class MedicalRetriever:
    """Multimodal retriever using BiomedCLIP + FAISS index (mirrors federated.py)."""
    def __init__(self, dataset_name=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dataset_name = dataset_name
        self.index = faiss.IndexFlatIP(1024)
        self.metadata = []

    def build_index(self, dataset, biomed_model, preprocess, tokenizer):
        embeds = []
        for item in dataset:
            img = item['image'].convert('RGB')
            q = str(item['question'])
            img_inp = preprocess(img).unsqueeze(0).to(self.device)
            txt_inp = tokenizer([q]).to(self.device)
            with torch.no_grad():
                img_f = biomed_model.encode_image(img_inp)
                txt_f = biomed_model.encode_text(txt_inp)
                img_f = img_f / img_f.norm(dim=-1, keepdim=True)
                txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
                comb = torch.cat([img_f, txt_f], dim=-1)
                comb = comb / comb.norm(dim=-1, keepdim=True)
                embeds.append(comb.cpu().numpy()[0])

        base_embeds = np.array(embeds, dtype=np.float32)
        self.index.add(base_embeds)

        for item in dataset:
            self.metadata.append({"question": item['question'], "answer": item['answer']})

        return base_embeds

    def compute_queries(self, query_dataset, biomed_model, preprocess, tokenizer):
        embeds = []
        for item in query_dataset:
            img = item['image'].convert('RGB')
            q = str(item['question'])
            img_inp = preprocess(img).unsqueeze(0).to(self.device)
            txt_inp = tokenizer([q]).to(self.device)
            with torch.no_grad():
                img_f = biomed_model.encode_image(img_inp)
                txt_f = biomed_model.encode_text(txt_inp)
                img_f = img_f / img_f.norm(dim=-1, keepdim=True)
                txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
                comb = torch.cat([img_f, txt_f], dim=-1)
                comb = comb / comb.norm(dim=-1, keepdim=True)
                embeds.append(comb.cpu().numpy()[0])
        return np.array(embeds, dtype=np.float32)

    def search_cases(self, query_embed, c=3, avoid_self_idx=None):
        search_k = c + (1 if avoid_self_idx is not None else 0)
        if search_k > self.index.ntotal:
            search_k = self.index.ntotal
        if search_k == 0:
            return []

        D, I = self.index.search(query_embed.reshape(1, -1), search_k)
        results = []
        for idx in I[0]:
            if idx == avoid_self_idx:
                continue
            results.append(self.metadata[idx])
            if len(results) == c:
                break
        return results


# --- src/models/qwen2vl_llm.py ---
class Qwen2VLMedVQA:
    """
    Multimodal VLM baseline using Qwen2-VL with optional Multimodal RAG.

    Model options:
        "Qwen/Qwen2-VL-2B-Instruct"   ~4 GB VRAM (Fastest, ~4x speedup, recommended)
        "Qwen/Qwen2-VL-7B-Instruct"   ~8 GB VRAM (Heavier, slower)
    """
    def __init__(self, model_id="Qwen/Qwen2-VL-2B-Instruct", use_4bit=True, max_pixels=512*28*28):
        self.device   = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = model_id

        quantization_config = None
        if use_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )

        if torch.cuda.is_available():
            torch_dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        else:
            torch_dtype = torch.float32

        print(f"[Qwen2VL] Loading {model_id} ({'4-bit' if use_4bit else 'full'})...")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            device_map="auto" if use_4bit else self.device,
            torch_dtype=torch_dtype,
        )
        # Bounding max_pixels to 512*28*28 (~384 tokens vs 1280 tokens) reduces attention computation by 3-4x
        self.min_pixels = 256 * 28 * 28
        self.max_pixels = max_pixels
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        print(f"[Qwen2VL] Model ready on {self.device} (max_pixels: {self.max_pixels}).")

    def build_prompt_text(self, question: str, context: str = "") -> str:
        prompt_text = (
            "You are a precise medical AI assistant. "
            "Analyze the medical image and any retrieved clinical reference cases carefully.\n\n"
        )
        if context:
            prompt_text += f"Retrieved Knowledge:\n{context}\n\n"
        prompt_text += (
            f"Question: {question}\n\n"
            "Instructions:\n"
            "- Output ONLY the short answer word or phrase (1-3 words max).\n"
            "- For yes/no questions, output strictly 'yes' or 'no'.\n"
            "- Do NOT output complete sentences, explanations, or introductory text."
        )
        return prompt_text

    def predict(self, question: str, image: Image.Image, context: str = "") -> str:
        image = image.convert("RGB")
        prompt_text = self.build_prompt_text(question, context)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                        "min_pixels": self.min_pixels,
                        "max_pixels": self.max_pixels,
                    },
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs if video_inputs else None,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=False,
                num_beams=1,
            )

        prompt_len = inputs["input_ids"].shape[1]
        raw_ans = self.processor.tokenizer.decode(
            output_ids[0][prompt_len:], skip_special_tokens=True
        ).strip()
        return raw_ans


# --- VirtualClient (multimodal + RAG) ---
class VirtualClient:
    def __init__(self, client_id: str, local_dataset, rag_contexts: list, initial_weights: dict):
        self.client_id     = client_id
        self.local_dataset = local_dataset
        self.rag_contexts  = rag_contexts
        self.lora_weights  = {k: v.clone() for k, v in initial_weights.items()}

    def train_local(self, shared_llm: Qwen2VLMedVQA, epochs: int = 1):
        import torch.optim as optim

        print(f"  [{self.client_id}] Training locally for {epochs} epoch(s)...")
        model      = shared_llm.model
        processor  = shared_llm.processor
        device     = shared_llm.device
        min_pixels = getattr(shared_llm, "min_pixels", 256 * 28 * 28)
        max_pixels = getattr(shared_llm, "max_pixels", 512 * 28 * 28)

        model.load_state_dict(self.lora_weights, strict=False)
        model.train()

        optimizer          = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4
        )
        scaler             = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None
        total_loss         = 0.0
        steps              = 0
        accumulation_steps = 4
        indices            = list(range(len(self.local_dataset)))

        for epoch in range(epochs):
            random.shuffle(indices)
            optimizer.zero_grad()

            for i, idx in enumerate(indices):
                sample   = self.local_dataset[idx]
                question = sample['question']
                answer   = str(sample['answer']).strip()
                image    = sample['image'].convert("RGB")
                context  = self.rag_contexts[idx] if self.rag_contexts and idx < len(self.rag_contexts) else ""

                prompt_text = shared_llm.build_prompt_text(question, context)

                user_messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "image": image,
                                "min_pixels": min_pixels,
                                "max_pixels": max_pixels,
                            },
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]

                full_messages = user_messages + [
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": answer}],
                    }
                ]

                full_text = processor.apply_chat_template(
                    full_messages, tokenize=False, add_generation_prompt=False
                )

                image_inputs, video_inputs = process_vision_info(full_messages)
                inputs = processor(
                    text=[full_text],
                    images=image_inputs,
                    videos=video_inputs if video_inputs else None,
                    padding=True,
                    return_tensors="pt",
                ).to(device)

                answer_token_ids = processor.tokenizer.encode(
                    answer, add_special_tokens=False
                )
                full_len   = inputs["input_ids"].shape[1]
                ans_len    = len(answer_token_ids) + 1
                if full_text.endswith("\n"):
                    ans_len += 1
                prompt_len = max(full_len - ans_len, 0)

                labels = inputs["input_ids"].clone()
                labels[0, :prompt_len] = -100
                inputs["labels"] = labels

                if scaler is not None:
                    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    with torch.amp.autocast('cuda', dtype=amp_dtype):
                        outputs = model(**inputs)
                        loss    = outputs.loss / accumulation_steps
                    scaler.scale(loss).backward()

                    if (i + 1) % accumulation_steps == 0 or (i + 1) == len(indices):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()
                else:
                    outputs = model(**inputs)
                    loss    = outputs.loss / accumulation_steps
                    loss.backward()

                    if (i + 1) % accumulation_steps == 0 or (i + 1) == len(indices):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad()

                total_loss += loss.item() * accumulation_steps
                steps      += 1

                if i % 10 == 0:
                    print(
                        f"    [{self.client_id}] Epoch {epoch+1}/{epochs} | "
                        f"Step {i}/{len(indices)} | "
                        f"Loss: {loss.item() * accumulation_steps:.4f}   ",
                        end="\r",
                    )

        print()
        avg_loss = total_loss / steps if steps > 0 else 0.0

        raw_weights       = get_peft_model_state_dict(model)
        self.lora_weights = {}
        for name, param in raw_weights.items():
            if getattr(param, "device", None) and param.device.type == 'meta':
                self.lora_weights[name] = torch.zeros(param.shape, dtype=param.dtype, device='cpu')
            else:
                self.lora_weights[name] = param.clone().detach().cpu()

        return self.lora_weights, avg_loss


# --- Helpers ---
def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_open_answer(pred_text: str) -> str:
    """Strip conversational boilerplate prefixes so open-ended precision matches 1-word SLAKE refs."""
    cleaned = pred_text.strip().lower()
    clean_patterns = [
        r"^(the\s+(correct\s+)?answer\s+is\s*:?\s*)",
        r"^(based\s+on\s+the\s+(image|scan|ct|findings|mri|x-ray)\s*,?\s*(the\s+answer\s+is\s*:?\s*)?)",
        r"^(the\s+image\s+shows\s*:?\s*)",
        r"^(this\s+is\s+(an?|the)\s*)",
        r"^(answer\s*:?\s*)",
        r"^(it\s+is\s+(an?|the)?\s*)",
    ]
    for pat in clean_patterns:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned.strip(" .!?,;:")


def format_scores_for_json(c_scores, o_scores, question_type="all"):
    res = {}
    if question_type in ["all", "closed"]:
        res["Closed-Ended"] = {
            "Accuracy": round(c_scores.get('Accuracy', 0) * 100, 1),
            "F1-Score":  round(c_scores.get('F1-Score',  0) * 100, 1),
        }
    if question_type in ["all", "open"]:
        res["Open-Ended"] = {
            "BLEU":    round(o_scores.get('BLEU',    0) * 100, 1),
            "ROUGE-L": round(o_scores.get('ROUGE-L', 0) * 100, 1),
        }
    return res


def evaluate_dataset(shared_llm: Qwen2VLMedVQA, dataset, rag_contexts, evaluator: MedVQAEvaluator, question_type="all"):
    """Evaluate using multimodal inference (image + retrieved cases + question)."""
    shared_llm.model.eval()
    closed_preds, closed_refs = [], []
    open_preds,   open_refs   = [], []
    total            = len(dataset)
    start_infer_time = time.time()

    for i, sample in enumerate(dataset):
        print(f"    Evaluating: {i+1}/{total} samples...", end="\r")
        question     = sample['question']
        ground_truth = str(sample['answer']).lower().strip()
        image        = sample['image']
        context      = rag_contexts[i] if rag_contexts and i < len(rag_contexts) else ""

        is_closed = (
            sample.get('answer_type', '').upper().strip() == 'CLOSED'
            if 'answer_type' in sample and sample['answer_type'] is not None
            else (ground_truth in ['yes', 'no'] or len(ground_truth.split()) <= 2)
        )

        if question_type == "open"   and is_closed:  continue
        if question_type == "closed" and not is_closed: continue

        pred            = shared_llm.predict(question, image, context=context)
        pred_normalized = pred.strip().lower()

        # Normalise closed-ended predictions to 'yes' / 'no'
        if is_closed:
            first_word = (
                pred_normalized.split()[0].strip('.,!?;:')
                if pred_normalized.split() else pred_normalized
            )
            if first_word in ('yes', 'no'):
                pred_normalized = first_word
            elif 'yes' in pred_normalized:
                pred_normalized = 'yes'
            elif 'no'  in pred_normalized:
                pred_normalized = 'no'
            closed_preds.append(pred_normalized)
            closed_refs.append(ground_truth)
        else:
            cleaned_open = clean_open_answer(pred_normalized)
            open_preds.append(cleaned_open)
            open_refs.append(ground_truth)

    infer_time = round(time.time() - start_infer_time, 2)
    print(f"\nInference Time: {infer_time} seconds")

    return (
        evaluator.evaluate_closed_ended(closed_preds, closed_refs),
        evaluator.evaluate_open_ended(open_preds, open_refs),
        infer_time,
    )


# --- Main federated baseline simulation ---
def run_federated_baseline(num_clients, num_rounds, epochs, split_type, alpha,
                           question_type="all", max_samples=None,
                           model_id="Qwen/Qwen2-VL-2B-Instruct", use_4bit=True,
                           use_rag=True):
    print(
        f"\nSTARTING BASELINE FL (Multimodal Qwen2-VL + RAG={use_rag}):\n"
        f"  Clients: {num_clients} | Rounds: {num_rounds} | Local Epochs: {epochs}\n"
        f"  Split: {split_type.upper()} (Alpha={alpha if split_type == 'non-iid' else 'NA'})\n"
        f"  Question Type: {question_type.upper()} | Max Samples: {max_samples if max_samples is not None else 'ALL'}\n"
        f"  Model ID: {model_id}"
    )

    # ------------------------------------------------------------------ #
    #  Dataset                                                            #
    # ------------------------------------------------------------------ #
    vqa_rad      = load_dataset("mdwiratathya/SLAKE-vqa-english")
    vqa_rad_full = concatenate_datasets([vqa_rad["train"], vqa_rad["validation"], vqa_rad["test"]])

    eval_seed = 42
    random.seed(eval_seed)
    print(f"Using fixed dataset split seed: {eval_seed}")

    vqa_rad_full_shuffled = vqa_rad_full.shuffle(seed=eval_seed)
    eval_size             = min(451, int(0.2 * len(vqa_rad_full_shuffled)))
    vqa_rad_eval          = vqa_rad_full_shuffled.select(range(eval_size))
    vqa_rad_train_val     = vqa_rad_full_shuffled.select(range(eval_size, len(vqa_rad_full_shuffled)))

    val_size      = int(0.1 * len(vqa_rad_train_val))
    vqa_rad_val   = vqa_rad_train_val.select(range(val_size))
    vqa_rad_train = vqa_rad_train_val.select(range(val_size, len(vqa_rad_train_val)))

    print(f"Dataset split -> Train: {len(vqa_rad_train)}, Val: {len(vqa_rad_val)}, Test: {len(vqa_rad_eval)}")

    evaluator = MedVQAEvaluator()
    server    = FederatedServer()

    splitter = FederatedDataSplitter(
        vqa_rad_train,
        num_clients=num_clients,
        seed=42,
        question_type=question_type,
        max_samples=max_samples,
    )
    client_datasets = splitter.split_iid() if split_type == 'iid' else splitter.split_non_iid(alpha=alpha)

    total_samples = sum(len(ds) for ds in client_datasets)
    contributions = {
        f"Hospital_{i+1}": round((len(ds) / total_samples) * 100, 2)
        for i, ds in enumerate(client_datasets)
    }

    # ------------------------------------------------------------------ #
    #  Precompute RAG Contexts (BiomedCLIP + FAISS)                       #
    # ------------------------------------------------------------------ #
    client_rag_contexts = [[""] * len(ds) for ds in client_datasets]
    val_rag_contexts    = [""] * len(vqa_rad_val)
    eval_rag_contexts   = [""] * len(vqa_rad_eval)

    if use_rag:
        print("\n[RAG] Loading BiomedCLIP to precompute all FAISS indices and contexts...")
        device_clip = "cuda" if torch.cuda.is_available() else "cpu"
        biomed_model_name = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        biomed_model, preprocess = open_clip.create_model_from_pretrained(biomed_model_name)
        biomed_tokenizer = open_clip.get_tokenizer(biomed_model_name)
        biomed_model.to(device_clip).eval()

        # Global Evaluation Index built on full training set
        print("  Building global index on training set for validation & test retrieval...")
        retriever_global = MedicalRetriever("global")
        retriever_global.build_index(vqa_rad_train, biomed_model, preprocess, biomed_tokenizer)

        # Precompute eval test queries
        eval_queries = retriever_global.compute_queries(vqa_rad_eval, biomed_model, preprocess, biomed_tokenizer)
        eval_rag_contexts = []
        for i in range(len(vqa_rad_eval)):
            cases = retriever_global.search_cases(eval_queries[i], c=3)
            ctx = "\n".join([f"- Question: {c['question']}\n  Answer: {c['answer']}" for c in cases])
            eval_rag_contexts.append(ctx)

        # Precompute val queries
        val_queries = retriever_global.compute_queries(vqa_rad_val, biomed_model, preprocess, biomed_tokenizer)
        val_rag_contexts = []
        for i in range(len(vqa_rad_val)):
            cases = retriever_global.search_cases(val_queries[i], c=3)
            ctx = "\n".join([f"- Question: {c['question']}\n  Answer: {c['answer']}" for c in cases])
            val_rag_contexts.append(ctx)

        # Client local RAG (avoiding self index)
        client_rag_contexts = []
        for i, ds in enumerate(client_datasets):
            print(f"  Precomputing RAG for Hospital {i+1}...")
            retriever_local = MedicalRetriever(f"client_{i}")
            local_embeds = retriever_local.build_index(ds, biomed_model, preprocess, biomed_tokenizer)
            rag_ctx = []
            for j in range(len(ds)):
                cases = retriever_local.search_cases(local_embeds[j], c=3, avoid_self_idx=j)
                ctx = "\n".join([f"- Question: {c['question']}\n  Answer: {c['answer']}" for c in cases])
                rag_ctx.append(ctx)
            client_rag_contexts.append(rag_ctx)

        # Free BiomedCLIP completely from GPU
        del biomed_model
        del retriever_global
        clear_memory()
        print("[RAG] Context generation complete. BiomedCLIP freed from GPU.")

    # ------------------------------------------------------------------ #
    #  Output paths                                                       #
    # ------------------------------------------------------------------ #
    from datetime import datetime
    date_str       = datetime.now().strftime("%Y%m%d")
    timestamp_full = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("./data", exist_ok=True)
    alpha_str = str(alpha) if split_type == 'non-iid' else "NA"
    rag_tag   = "RAG" if use_rag else "noRAG"
    model_tag = "Qwen2VL2B" if "2B" in model_id else "Qwen2VL7B"
    file_name = (
        f"eval_results_{num_clients}clients_{num_rounds}rounds_"
        f"{split_type.upper()}_a{alpha_str}_{model_tag}_{rag_tag}_{date_str}_SLAKE.json"
    )
    json_path = os.path.join("./data", file_name)
    # If a file with the same name already exists today, append full timestamp to avoid overwriting
    if os.path.exists(json_path):
        file_name = (
            f"eval_results_{num_clients}clients_{num_rounds}rounds_"
            f"{split_type.upper()}_a{alpha_str}_{model_tag}_{rag_tag}_{timestamp_full}_SLAKE.json"
        )
        json_path = os.path.join("./data", file_name)

    results_dict = {
        "Experiment_Config": {
            "Date":                  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Num_Clients":           num_clients,
            "Max_Rounds_Configured": num_rounds,
            "Local_Epochs":          epochs,
            "Split_Type":            split_type.upper(),
            "Alpha":                 alpha if split_type == 'non-iid' else "NA",
            "Model_Type":            f"Baseline FL — Multimodal {model_id} ({rag_tag})",
            "RAG_Enabled":           use_rag,
        },
        "Training_Stats": {},
        "Results": {
            f"Baseline (Fed+{model_tag}+{rag_tag})": {}
        },
    }

    def save_progress(phase_name: str):
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results_dict, f, indent=4, ensure_ascii=False)
        print(f"[Save] '{phase_name}' -> {file_name}")

    # ------------------------------------------------------------------ #
    #  Load Qwen2-VL + LoRA                                               #
    # ------------------------------------------------------------------ #
    print(f"\n>>> INITIALIZING SHARED {model_id} MULTIMODAL ENGINE...")
    shared_llm = Qwen2VLMedVQA(model_id=model_id, use_4bit=use_4bit, max_pixels=512*28*28)
    shared_llm.model = prepare_model_for_kbit_training(shared_llm.model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    shared_llm.model = get_peft_model(shared_llm.model, lora_config)

    initial_lora_weights = {}
    for k, v in get_peft_model_state_dict(shared_llm.model).items():
        if getattr(v, "device", None) and v.device.type == 'meta':
            initial_lora_weights[k] = torch.zeros(v.shape, dtype=v.dtype, device='cpu')
        else:
            initial_lora_weights[k] = v.clone().cpu()

    print(f"\n==================== EXPERIMENT: SLAKE ({model_tag} {rag_tag}) ====================")
    shared_llm.model.load_state_dict(initial_lora_weights, strict=False)

    checkpoint_path = (
        f"./model_checkpoints/lora_{model_tag}_{rag_tag}_{num_clients}clients_"
        f"{num_rounds}rounds_{epochs}epochs_{split_type}_a{alpha_str}_{date_str}_SLAKE.pt"
    )
    fallback_checkpoint_path = (
        f"./model_checkpoints/lora_{model_tag}_{rag_tag}_{num_clients}clients_"
        f"{num_rounds}rounds_{epochs}epochs_{split_type}_a{alpha_str}_SLAKE.pt"
    )
    os.makedirs("./model_checkpoints", exist_ok=True)

    global_weights   = None
    start_round      = 1
    best_loss        = float('inf')
    patience         = 3
    patience_counter = 0
    actual_rounds    = 0
    final_loss       = 0.0
    start_train_time = time.time()
    total_train_time = 0.0

    # Resume checkpoint if exists (check dated path first, then fallback)
    target_ckpt = checkpoint_path if os.path.exists(checkpoint_path) else (
        fallback_checkpoint_path if os.path.exists(fallback_checkpoint_path) else None
    )
    if target_ckpt:
        print(f"\n[LOAD] Found existing checkpoint: {target_ckpt}")
        ckpt = torch.load(target_ckpt, map_location='cpu')
        if isinstance(ckpt, dict) and 'weights' in ckpt:
            global_weights   = ckpt['weights']
            start_round      = ckpt.get('round', num_rounds) + 1
            best_loss        = ckpt.get('best_loss', float('inf'))
            patience_counter = ckpt.get('patience_counter', 0)
        else:
            global_weights = ckpt
            start_round    = num_rounds + 1

        if start_round > num_rounds:
            print("Weights loaded — skipping training.")
            actual_rounds = "Loaded from checkpoint"
            final_loss    = best_loss if best_loss != float('inf') else 0.0
        else:
            print(f"Resuming from Round {start_round}...")

    # ------------------------------------------------------------------ #
    #  Federated training loop                                            #
    # ------------------------------------------------------------------ #
    clients = []
    if start_round <= num_rounds:
        for i in range(num_clients):
            init_w = global_weights if global_weights is not None else initial_lora_weights
            clients.append(VirtualClient(f"Hospital_{i+1}", client_datasets[i], client_rag_contexts[i], init_w))

        for round_num in range(start_round, num_rounds + 1):
            print(f"\n  [SLAKE-{model_tag}] Round {round_num}/{num_rounds}: Training...")
            client_weights_list = []
            client_losses       = []

            for client in clients:
                weights, loss = client.train_local(shared_llm, epochs=epochs)
                client_weights_list.append(weights)
                client_losses.append(loss)

            client_sizes   = [len(c.local_dataset) for c in clients]
            global_weights = server.aggregate_weights(client_weights_list, client_sizes=client_sizes)

            for client in clients:
                client.lora_weights = {k: v.clone() for k, v in global_weights.items()}

            avg_loss      = sum(client_losses) / len(client_losses)
            final_loss    = avg_loss
            actual_rounds = round_num
            print(f"  [SLAKE-{model_tag}] Round {round_num} Avg Loss: {avg_loss:.4f}")

            if avg_loss < best_loss - 0.001:
                best_loss        = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1

            torch.save({
                'round':            round_num,
                'weights':          global_weights,
                'best_loss':        best_loss,
                'patience_counter': patience_counter,
            }, checkpoint_path)
            print(f"  [SLAKE-{model_tag}] Saved Round {round_num} checkpoint.")

            if patience_counter >= patience:
                print(f"  [SLAKE-{model_tag}] Early stopping triggered at round {round_num}.")
                break

        total_train_time = round(time.time() - start_train_time, 2)

    results_dict["Training_Stats"]["SLAKE"] = {
        "Client_Data_Contributions_Percent": contributions,
        "Actual_Rounds_Run":                 actual_rounds,
        "Final_Average_Loss":                round(final_loss, 4) if isinstance(final_loss, (int, float)) else final_loss,
        "Training_Time_Seconds":             total_train_time,
    }

    # ------------------------------------------------------------------ #
    #  Evaluation                                                         #
    # ------------------------------------------------------------------ #
    shared_llm.model.load_state_dict(global_weights, strict=False)
    res_key = f"Baseline (Fed+{model_tag}+{rag_tag})"

    print(f"\nEvaluating SLAKE Validation Set ({model_tag} {rag_tag})...")
    val_c, val_o, val_t = evaluate_dataset(shared_llm, vqa_rad_val, val_rag_contexts, evaluator, question_type=question_type)
    results_dict["Results"][res_key]["SLAKE_Validation"] = \
        format_scores_for_json(val_c, val_o, question_type=question_type)

    print(f"\nEvaluating SLAKE Test Set ({model_tag} {rag_tag})...")
    pv_c, pv_o, pv_t = evaluate_dataset(shared_llm, vqa_rad_eval, eval_rag_contexts, evaluator, question_type=question_type)
    results_dict["Results"][res_key]["SLAKE_Test"] = \
        format_scores_for_json(pv_c, pv_o, question_type=question_type)
    results_dict["Results"][res_key]["Inference_Time_Seconds"] = round(pv_t, 2)

    save_progress("All Experiments Completed")
    print(f"\nCOMPLETED! Results saved to: {json_path}")

    if 'clients' in locals():
        del clients
    del client_datasets
    clear_memory()


# --- Interactive CLI ---
def get_user_setup():
    print("=== Federated Learning Baseline with Multimodal Qwen2-VL + RAG ===")

    while True:
        try:
            num_clients = int(input("\n1. Enter the number of participating Hospitals (e.g., 2, 3, 5): "))
            if num_clients >= 2: break
            else: print("At least 2 Hospitals are required!")
        except ValueError: print("Please enter a valid integer!")

    while True:
        try:
            num_rounds = int(input("2. Enter the max communication rounds (e.g., 3, 5, 10): "))
            if num_rounds >= 1: break
            else: print("At least 1 round is required!")
        except ValueError: print("Please enter a valid integer!")

    while True:
        try:
            epochs = int(input("3. Enter local Epochs per Hospital (1 recommended for speed): "))
            if epochs >= 1: break
            else: print("At least 1 epoch is required!")
        except ValueError: print("Please enter a valid integer!")

    while True:
        split_type = input("4. Select data splitting mode ('iid' or 'non-iid'): ").strip().lower()
        if split_type in ['iid', 'non-iid']: break
        else: print("Only 'iid' or 'non-iid' are accepted!")

    alpha = 0.5
    if split_type == 'non-iid':
        while True:
            try:
                alpha = float(input("5. Enter Alpha (e.g., 0.1 extreme, 0.5 moderate): "))
                if alpha > 0: break
                else: print("Alpha must be > 0!")
            except ValueError: print("Please enter a valid float!")

    while True:
        question_type = input("6. Select question type ('all', 'closed', 'open'): ").strip().lower()
        if question_type in ['all', 'closed', 'open']: break
        else: print("Only 'all', 'closed', or 'open' are accepted!")

    max_samples = None
    while True:
        s = input("7. Max training samples per dataset (e.g. 150 for FAST run, Enter for all): ").strip()
        if s == "":
            max_samples = None
            break
        try:
            max_samples = int(s)
            if max_samples >= 1: break
            else: print("Must be at least 1!")
        except ValueError:
            print("Please enter a valid integer or press Enter!")

    # Model choice for speed
    print("\n8. Select Qwen2-VL Model Variant:")
    print("   [1] Qwen/Qwen2-VL-2B-Instruct  (FASTEST ~3-4x speedup, ~4 GB VRAM - Recommended)")
    print("   [2] Qwen/Qwen2-VL-7B-Instruct  (Heavier ~8 GB VRAM, slower)")
    choice = input("Enter choice [1 or 2, default=1]: ").strip()
    if choice == "2":
        model_id = "Qwen/Qwen2-VL-7B-Instruct"
    else:
        model_id = "Qwen/Qwen2-VL-2B-Instruct"

    # RAG toggle
    rag_in = input("\n9. Enable Multimodal RAG (BiomedCLIP + FAISS)? ('y' or 'n', default='y'): ").strip().lower()
    use_rag = False if rag_in == 'n' else True

    return num_clients, num_rounds, epochs, split_type, alpha, question_type, max_samples, model_id, use_rag


if __name__ == "__main__":
    args = get_user_setup()
    run_federated_baseline(
        num_clients=args[0],
        num_rounds=args[1],
        epochs=args[2],
        split_type=args[3],
        alpha=args[4],
        question_type=args[5],
        max_samples=args[6],
        model_id=args[7],
        use_rag=args[8],
    )
