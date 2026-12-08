from datetime import datetime
import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import gc
import re
import time
import torch
import random
import warnings
import csv
import numpy as np
import torch.nn as nn
from PIL import Image
from datasets import load_dataset, Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, get_peft_model_state_dict
from sklearn.metrics import f1_score
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# --- src/data_processing/data_splitter.py ---
class FederatedDataSplitter:
    @staticmethod
    def is_closed_ended(item) -> bool:
        if 'answer_type' in item and item['answer_type'] is not None:
            return str(item['answer_type']).upper().strip() == 'CLOSED'
        ans = str(item.get('answer', '')).lower().strip()
        return ans in ['yes', 'no'] or len(ans.split()) <= 2

    def __init__(self, dataset: Dataset, num_clients: int = 2, seed: int = None, question_type: str = "all", max_samples: int = None):
        self.num_clients = num_clients
        self.seed = seed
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
            print(f"[DataSplitter] Filtered dataset to {question_type} questions: {len(dataset)} -> {len(filtered_dataset)} samples.")
            
        self.dataset = filtered_dataset
        
    def split_iid(self):
        import random
        shuffle_seed = random.randint(0, 1000000) if self.seed is None else self.seed
        shuffled_dataset = self.dataset.shuffle(seed=shuffle_seed)
        split_size = len(shuffled_dataset) // self.num_clients
        print(f"[DataSplitter] IID split with seed {shuffle_seed}")
        
        client_datasets = []
        for i in range(self.num_clients):
            start_idx = i * split_size
            end_idx = len(shuffled_dataset) if i == self.num_clients - 1 else (i + 1) * split_size
            client_ds = shuffled_dataset.select(range(start_idx, end_idx))
            
            if self.max_samples is not None:
                client_ds = client_ds.select(range(min(self.max_samples, len(client_ds))))
                print(f"[DataSplitter] Limited Hospital {i+1} dataset to {len(client_ds)} samples (max_samples={self.max_samples}).")
                
            client_datasets.append(client_ds)
        return client_datasets

    def split_non_iid(self, alpha: float = 0.5):
        import random
        dirichlet_seed = random.randint(0, 1000000) if self.seed is None else self.seed
        np.random.seed(dirichlet_seed)
        print(f"[DataSplitter] Non-IID split with seed {dirichlet_seed}")
        
        num_classes = 5
        answers = [str(ans).lower().strip() for ans in self.dataset['answer']]
        classes = np.array([hash(ans) % num_classes for ans in answers])
        class_indices = {c: np.where(classes == c)[0] for c in range(num_classes)}
        client_indices = [[] for _ in range(self.num_clients)]
        
        for c in range(num_classes):
            idx = class_indices[c]
            np.random.shuffle(idx)
            if len(idx) == 0:
                continue
            proportions = np.random.dirichlet(np.repeat(alpha, self.num_clients))
            proportions = proportions / proportions.sum()
            split_points = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
            idx_splits = np.split(idx, split_points)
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
            
        print(f"[DataSplitter] Non-IID splitted (alpha={alpha}).")
        for i, ds in enumerate(client_datasets):
            print(f"Hospital {i+1} receives: {len(ds)} photos (max_samples={self.max_samples}).")
        return client_datasets

# --- src/federated/server.py ---
class FederatedServer:
    def __init__(self):
        self.global_weights = None
        print("\n[Server] The central server started up")

    def aggregate_weights(self, client_weights_list, client_sizes=None):
        print("\n[Server] Merging weights...")
        if client_sizes is not None:
            total_samples = sum(client_sizes)
            weights = [size / total_samples for size in client_sizes]
        else:
            weights = [1.0 / len(client_weights_list)] * len(client_weights_list)
        
        keys = client_weights_list[0].keys()
        averaged_weights = {}
        for key in keys:
            tensors = [w[key] for w in client_weights_list]
            weighted_tensors = [t.to(torch.float32) * w for t, w in zip(tensors, weights)]
            avg_tensor = torch.stack(weighted_tensors).sum(dim=0)
            averaged_weights[key] = avg_tensor.to(tensors[0].dtype)
            
        self.global_weights = averaged_weights
        print("[Server] Done, new Global Model created")
        return self.global_weights

# --- src/evaluation/metrics.py ---
class MedVQAEvaluator:
    def __init__(self):
        pass

    def evaluate_closed_ended(self, preds, refs):
        cleaned_preds = [str(p).lower().strip() for p in preds]
        cleaned_refs = [str(r).lower().strip() for r in refs]

        correct = 0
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
        cleaned_preds = [str(p).lower().strip() for p in preds]
        cleaned_refs = [str(r).lower().strip() for r in refs]

        bleu_scores = []
        rouge_l_scores = []

        for p, r in zip(cleaned_preds, cleaned_refs):
            p_tokens = p.split()
            r_tokens = r.split()

            if not r_tokens or not p_tokens:
                bleu_scores.append(0.0)
                rouge_l_scores.append(0.0)
                continue

            common_tokens = set(p_tokens).intersection(set(r_tokens))
            precision = len(common_tokens) / len(p_tokens)
            recall = len(common_tokens) / len(r_tokens)

            if precision + recall == 0:
                bleu, rouge = 0.0, 0.0
            else:
                brevity_penalty = 1.0 if len(p_tokens) > len(r_tokens) else np.exp(1 - len(r_tokens) / len(p_tokens))
                bleu = brevity_penalty * precision
                rouge = recall

            bleu_scores.append(bleu)
            rouge_l_scores.append(rouge)

        avg_bleu = np.mean(bleu_scores) if bleu_scores else 0.0
        avg_rouge_l = np.mean(rouge_l_scores) if rouge_l_scores else 0.0

        return {"BLEU": avg_bleu, "ROUGE-L": avg_rouge_l}

def clean_open_answer(pred_text: str) -> str:
    """Strip conversational boilerplate prefixes so open-ended answers match concise SLAKE refs."""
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


# --- src/models/qwen2vl_llm.py ---
class Qwen2VLMedVQA:
    def __init__(self, model_id="Qwen/Qwen2-VL-2B-Instruct", use_4bit=False, max_pixels=384 * 28 * 28):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = model_id
        self.use_4bit = use_4bit and self.device == "cuda"
        self.min_pixels = 256 * 28 * 28
        self.max_pixels = max_pixels

        quantization_config = None
        if self.use_4bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )

        if self.device == "cuda":
            torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            torch_dtype = torch.float32

        load_kwargs = {"torch_dtype": torch_dtype}
        if self.use_4bit:
            load_kwargs["quantization_config"] = quantization_config
            load_kwargs["device_map"] = "auto"

        print(f"[Qwen2VL] Loading {model_id} ({'4-bit' if self.use_4bit else str(torch_dtype)})...")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
        if not self.use_4bit:
            self.model.to(self.device)

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @staticmethod
    def build_prompt_text(question: str) -> str:
        return (
            "You are a precise medical AI assistant. Analyze the medical image carefully.\n\n"
            f"Question: {question}\n\n"
            "Instructions:\n"
            "- Output ONLY the short answer word or phrase (1-3 words max).\n"
            "- For yes/no questions, output strictly 'yes' or 'no'.\n"
            "- Do NOT output complete sentences or explanations."
        )

    def build_user_messages(self, image: Image.Image, question: str) -> list:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.build_prompt_text(question)},
                ],
            }
        ]

    def predict(self, question: str, image: Image.Image) -> str:
        return self.predict_batch([question], [image], batch_size=1)[0]

    def predict_batch(self, questions, images, batch_size=8, max_new_tokens=30):
        orig_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        results = []
        try:
            for start in range(0, len(questions), batch_size):
                batch_q = questions[start:start + batch_size]
                batch_imgs = [img.convert("RGB") for img in images[start:start + batch_size]]
                batch_texts = [
                    self.processor.apply_chat_template(
                        self.build_user_messages(img, q),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for img, q in zip(batch_imgs, batch_q)
                ]
                inputs = self.processor(
                    text=batch_texts,
                    images=batch_imgs,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)

                with torch.no_grad():
                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        num_beams=1,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )

                prompt_len = inputs["input_ids"].shape[1]
                for seq in output_ids:
                    raw_ans = self.tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                    results.append(raw_ans)
        finally:
            self.tokenizer.padding_side = orig_padding_side
        return results


# --- VirtualClient ---
class VirtualClient:
    def __init__(self, client_id, local_dataset, initial_weights):
        self.client_id = client_id
        self.local_dataset = local_dataset
        self.lora_weights = {k: v.clone() for k, v in initial_weights.items()}

    def train_local(self, shared_vlm: Qwen2VLMedVQA, epochs=1, batch_size=4):
        import torch.optim as optim

        print(f"  [{self.client_id}] Training locally for {epochs} epoch(s) (batch_size={batch_size})...")
        model = shared_vlm.model
        processor = shared_vlm.processor
        tokenizer = shared_vlm.tokenizer
        device = shared_vlm.device

        model.load_state_dict(self.lora_weights, strict=False)
        model.train()

        use_cuda = torch.cuda.is_available()
        use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
        use_fp16 = use_cuda and not use_bf16

        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
        scaler = torch.amp.GradScaler('cuda') if use_fp16 else None

        total_loss = 0.0
        steps = 0
        accumulation_steps = 1
        indices = list(range(len(self.local_dataset)))

        orig_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            for epoch in range(epochs):
                random.shuffle(indices)
                optimizer.zero_grad()
                num_batches = (len(indices) + batch_size - 1) // batch_size

                for b_idx in range(num_batches):
                    batch_indices = indices[b_idx * batch_size : (b_idx + 1) * batch_size]
                    batch_imgs = []
                    batch_full_texts = []
                    batch_suf_lens = []

                    for idx in batch_indices:
                        sample = self.local_dataset[idx]
                        question = sample['question']
                        answer = str(sample['answer']).strip()
                        image = sample['image'].convert("RGB")

                        user_messages = shared_vlm.build_user_messages(image, question)
                        full_messages = user_messages + [
                            {"role": "assistant", "content": [{"type": "text", "text": answer}]}
                        ]

                        prompt_text = processor.apply_chat_template(
                            user_messages, tokenize=False, add_generation_prompt=True
                        )
                        full_text = processor.apply_chat_template(
                            full_messages, tokenize=False, add_generation_prompt=False
                        )
                        suffix_text = full_text[len(prompt_text):] if full_text.startswith(prompt_text) else f"{answer}{tokenizer.eos_token or ''}\n"
                        suf_len = len(tokenizer.encode(suffix_text, add_special_tokens=False))

                        batch_imgs.append(image)
                        batch_full_texts.append(full_text)
                        batch_suf_lens.append(suf_len)

                    inputs = processor(
                        text=batch_full_texts,
                        images=batch_imgs,
                        padding=True,
                        return_tensors="pt",
                    ).to(device)

                    labels = inputs["input_ids"].clone()
                    for row_i, suf_len in enumerate(batch_suf_lens):
                        seq_len = int(inputs["attention_mask"][row_i].sum().item())
                        prompt_len = max(seq_len - suf_len, 0)
                        labels[row_i, :prompt_len] = -100
                        labels[row_i, seq_len:] = -100
                    inputs["labels"] = labels

                    if use_cuda:
                        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
                        with torch.amp.autocast('cuda', dtype=amp_dtype):
                            outputs = model(**inputs)
                            loss = outputs.loss / accumulation_steps
                    else:
                        outputs = model(**inputs)
                        loss = outputs.loss / accumulation_steps

                    if scaler is not None:
                        scaler.scale(loss).backward()
                        if (b_idx + 1) % accumulation_steps == 0 or (b_idx + 1) == num_batches:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad()
                    else:
                        loss.backward()
                        if (b_idx + 1) % accumulation_steps == 0 or (b_idx + 1) == num_batches:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                            optimizer.zero_grad()

                    step_loss = loss.item() * accumulation_steps
                    total_loss += step_loss
                    steps += 1

                    if b_idx % 5 == 0 or (b_idx + 1) == num_batches:
                        print(f"    [{self.client_id}] Epoch {epoch+1}/{epochs} | Batch {b_idx+1}/{num_batches} | Loss: {step_loss:.4f}   ", end="\r")
        finally:
            tokenizer.padding_side = orig_padding_side

        print()
        avg_loss = total_loss / steps if steps > 0 else 0.0

        raw_weights = get_peft_model_state_dict(model)
        self.lora_weights = {}
        for name, param in raw_weights.items():
            if getattr(param, "device", None) and param.device.type == 'meta':
                self.lora_weights[name] = torch.zeros(param.shape, dtype=param.dtype, device='cpu')
            else:
                self.lora_weights[name] = param.clone().detach().cpu()

        return self.lora_weights, avg_loss

def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def format_scores_for_json(c_scores, o_scores, question_type="all"):
    res = {}
    if question_type in ["all", "closed"]:
        res["Closed-Ended"] = {
            "Accuracy": round(c_scores.get('Accuracy', 0) * 100, 1),
            "F1-Score": round(c_scores.get('F1-Score', 0) * 100, 1)
        }
    if question_type in ["all", "open"]:
        res["Open-Ended"] = {
            "BLEU": round(o_scores.get('BLEU', 0) * 100, 1),
            "ROUGE-L": round(o_scores.get('ROUGE-L', 0) * 100, 1)
        }
    return res

def evaluate_dataset(shared_vlm: Qwen2VLMedVQA, dataset, evaluator, question_type="all", batch_size=8):
    shared_vlm.model.eval()
    closed_preds, closed_refs, open_preds, open_refs = [], [], [], []
    start_infer_time = time.time()

    questions, images, refs, is_closed_list = [], [], [], []
    for sample in dataset:
        ground_truth = str(sample['answer']).lower().strip()
        is_closed = (sample.get('answer_type', '').upper().strip() == 'CLOSED') if 'answer_type' in sample and sample['answer_type'] is not None else (ground_truth in ['yes', 'no'] or len(ground_truth.split()) <= 2)
        if question_type == "open" and is_closed:
            continue
        if question_type == "closed" and not is_closed:
            continue
        questions.append(sample['question'])
        images.append(sample['image'])
        refs.append(ground_truth)
        is_closed_list.append(is_closed)

    total = len(questions)
    print(f"    Evaluating {total} samples (batch_size={batch_size})...")
    preds = shared_vlm.predict_batch(questions, images, batch_size=batch_size, max_new_tokens=30)

    for pred, ground_truth, is_closed in zip(preds, refs, is_closed_list):
        pred_normalized = pred.strip().lower()
        if is_closed:
            first_word = pred_normalized.split()[0].strip('.,!?;:') if pred_normalized.split() else pred_normalized
            if first_word in ('yes', 'no'):
                pred_normalized = first_word
            elif 'yes' in pred_normalized:
                pred_normalized = 'yes'
            elif 'no' in pred_normalized:
                pred_normalized = 'no'
            closed_preds.append(pred_normalized)
            closed_refs.append(ground_truth)
        else:
            open_preds.append(clean_open_answer(pred_normalized))
            open_refs.append(ground_truth)

    infer_time = round(time.time() - start_infer_time, 2)
    print(f"Inference Time: {infer_time} seconds")
    
    return evaluator.evaluate_closed_ended(closed_preds, closed_refs), evaluator.evaluate_open_ended(open_preds, open_refs), infer_time


def prepare_slake_dataset():
    from datasets import concatenate_datasets
    slake = load_dataset("mdwiratathya/SLAKE-vqa-english")
    slake_full = concatenate_datasets([slake["train"], slake["validation"], slake["test"]])

    eval_seed = 42
    random.seed(eval_seed)
    print(f"Using fixed dataset split seed: {eval_seed}")

    slake_full_shuffled = slake_full.shuffle(seed=eval_seed)
    eval_size = min(451, int(0.2 * len(slake_full_shuffled)))
    slake_eval = slake_full_shuffled.select(range(eval_size))
    slake_train_val = slake_full_shuffled.select(range(eval_size, len(slake_full_shuffled)))

    val_size = int(0.1 * len(slake_train_val))
    slake_val = slake_train_val.select(range(val_size))
    slake_train = slake_train_val.select(range(val_size, len(slake_train_val)))

    print(f"Dataset split: Train: {len(slake_train)}, Validation: {len(slake_val)}, Test: {len(slake_eval)}")
    return {"train": slake_train, "val": slake_val, "eval": slake_eval}


def save_result_to_csv(csv_path, row_dict):
    headers = [
        "Num_Clients",
        "Split_Type",
        "Alpha",
        "Max_Rounds",
        "Actual_Rounds",
        "Local_Epochs",
        "Final_Avg_Loss",
        "Training_Time_Sec",
        "Val_Closed_Acc",
        "Val_Closed_F1",
        "Val_Open_BLEU",
        "Val_Open_ROUGE_L",
        "Test_Closed_Acc",
        "Test_Closed_F1",
        "Test_Open_BLEU",
        "Test_Open_ROUGE_L",
        "Inference_Time_Sec"
    ]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)
        f.flush()
        os.fsync(f.fileno())
    print(f"\n[CSV Summary] Result saved directly to: {csv_path}")


def save_round_progress_to_csv(csv_path, row_dict):
    headers = [
        "Num_Clients",
        "Split_Type",
        "Alpha",
        "Round",
        "Max_Rounds",
        "Avg_Loss",
        "Best_Loss",
        "Patience_Counter",
        "Timestamp"
    ]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)
        f.flush()
        os.fsync(f.fileno())


def is_experiment_in_csv(csv_path, num_clients, split_type, alpha):
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return False
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            target_alpha = str(alpha) if split_type.lower() == 'non-iid' else "NA"
            for row in reader:
                try:
                    c_num = int(row.get("Num_Clients", -1))
                    c_split = str(row.get("Split_Type", "")).upper()
                    c_alpha = str(row.get("Alpha", ""))
                    if c_num == num_clients and c_split == split_type.upper() and c_alpha == target_alpha:
                        return True
                except ValueError:
                    continue
    except Exception as e:
        print(f"[WARN] Error reading {csv_path}: {e}")
    return False


def run_federated_simulation(num_clients, num_rounds, epochs, split_type, alpha, question_type="all", max_samples=None, csv_path="./data/summary_results_clients_qwen2vl2b_no_mrag_SLAKE.csv", precomputed=None):
    print(f"\nSTARTING BASELINE FL (MULTIMODAL QWEN2-VL-2B NO mRAG - SLAKE): {num_clients} Clients | {num_rounds} Rounds | {epochs} Epochs | {split_type.upper()} | Alpha = {alpha if split_type == 'non-iid' else 'NA'} | Question Type = {question_type.upper()} | Max Samples = {max_samples if max_samples is not None else 'ALL'}")

    if precomputed is None:
        precomputed = prepare_slake_dataset()

    vqa_rad_train = precomputed["train"]
    vqa_rad_val = precomputed["val"]
    vqa_rad_eval = precomputed["eval"]
    
    evaluator = MedVQAEvaluator()
    server = FederatedServer()

    # Split Data
    splitter_seed_rad = 42
    splitter_rad = FederatedDataSplitter(vqa_rad_train, num_clients=num_clients, seed=splitter_seed_rad, question_type=question_type, max_samples=max_samples)
    if split_type == 'iid':
        client_datasets_rad = splitter_rad.split_iid()
    else:
        client_datasets_rad = splitter_rad.split_non_iid(alpha=alpha)
        
    total_samples_rad = sum(len(ds) for ds in client_datasets_rad)
    contributions_rad = {f"Hospital_{i+1}": round((len(ds) / total_samples_rad) * 100, 2) for i, ds in enumerate(client_datasets_rad)}

    os.makedirs("./data", exist_ok=True)
    alpha_str = str(alpha) if split_type == 'non-iid' else "NA"
    file_name = f"eval_results_{num_clients}clients_{num_rounds}rounds_{split_type.upper()}_a{alpha_str}_qwen2vl2b_no_mrag_SLAKE.json"
    json_path = os.path.join("./data", file_name)
    
    results_dict = {
        "Experiment_Config": {
            "Num_Clients": num_clients,
            "Max_Rounds_Configured": num_rounds,
            "Local_Epochs": epochs,
            "Split_Type": split_type.upper(),
            "Alpha": alpha if split_type == 'non-iid' else "NA",
            "Model_Type": "Baseline FL (Multimodal Qwen2-VL-2B-Instruct) No mRAG"
        },
        "Training_Stats": {},
        "Results": {
            "Baseline (Fed Qwen2-VL-2B No-mRAG)": {}
        }
    }

    def save_current_progress(phase_name):
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results_dict, f, indent=4, ensure_ascii=False)
        print(f"Saved progress '{phase_name}' to: {file_name}")

    print("\n>>> INITIALIZING SHARED QWEN2-VL-2B MULTIMODAL ENGINE (NO mRAG)...")
    shared_vlm = Qwen2VLMedVQA(model_id="Qwen/Qwen2-VL-2B-Instruct", use_4bit=False, max_pixels=384 * 28 * 28)
    if shared_vlm.use_4bit:
        shared_vlm.model = prepare_model_for_kbit_training(shared_vlm.model)
    lora_config = LoraConfig(
        r=16, 
        lora_alpha=32, 
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
        lora_dropout=0.05, 
        bias="none", 
        task_type="CAUSAL_LM"
    )
    shared_vlm.model = get_peft_model(shared_vlm.model, lora_config)
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        for p in shared_vlm.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    
    initial_lora_weights = {}
    for k, v in get_peft_model_state_dict(shared_vlm.model).items():
        if getattr(v, "device", None) and v.device.type == 'meta':
            initial_lora_weights[k] = torch.zeros(v.shape, dtype=v.dtype, device='cpu')
        else:
            initial_lora_weights[k] = v.clone().cpu()

    print(f"\n==================== EXPERIMENT: SLAKE ({num_clients} CLIENTS, ALPHA={alpha_str} - QWEN2-VL-2B NO mRAG) ====================")
    shared_vlm.model.load_state_dict(initial_lora_weights, strict=False)
    
    checkpoint_slake = f"./model_checkpoints/lora_qwen2vl2b_slake_{num_clients}clients_{num_rounds}rounds_{epochs}epochs_{split_type}_a{alpha_str}_no_mrag.pt"
    os.makedirs("./model_checkpoints", exist_ok=True)

    global_weights = None
    start_round = 1
    best_loss = float('inf')
    patience = 3
    patience_counter = 0
    actual_rounds = 0
    final_loss = 0.0
    total_train_time_rad = 0.0
    start_train_time = time.time()

    if os.path.exists(checkpoint_slake):
        print(f"\n[LOAD] Found existing trained weights checkpoint for SLAKE: {checkpoint_slake}")
        checkpoint = torch.load(checkpoint_slake, map_location='cpu')
        if isinstance(checkpoint, dict) and 'weights' in checkpoint:
            global_weights = checkpoint['weights']
            start_round = checkpoint.get('round', num_rounds) + 1
            best_loss = checkpoint.get('best_loss', float('inf'))
            patience_counter = checkpoint.get('patience_counter', 0)
        else:
            global_weights = checkpoint
            start_round = num_rounds + 1
            
        if start_round > num_rounds:
            print("Loading saved weights and skipping training...")
            actual_rounds = "Loaded from checkpoint"
            final_loss = best_loss if best_loss != float('inf') else 0.0
        else:
            print(f"Resuming training from Round {start_round}...")

    clients = []
    if start_round <= num_rounds:
        for i in range(num_clients):
            initial_client_weights = global_weights if global_weights is not None else initial_lora_weights
            clients.append(VirtualClient(f"Hospital_{i+1}", client_datasets_rad[i], initial_client_weights))
            
        for round_num in range(start_round, num_rounds + 1):
            print(f"  [SLAKE] Round {round_num}/{num_rounds}: Training...")
            client_weights_list = []
            client_losses = []
            
            for client in clients:
                weights, loss = client.train_local(shared_vlm, epochs=epochs)
                client_weights_list.append(weights)
                client_losses.append(loss)
                
            client_sizes = [len(c.local_dataset) for c in clients]
            global_weights = server.aggregate_weights(client_weights_list, client_sizes=client_sizes)
            
            for client in clients:
                client.lora_weights = {k: v.clone() for k, v in global_weights.items()}
                
            avg_loss = sum(client_losses) / len(client_losses)
            final_loss = avg_loss
            actual_rounds = round_num
            print(f"  [SLAKE] Round {round_num} Avg Loss: {avg_loss:.4f}")
            
            if avg_loss < best_loss - 0.001:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                
            torch.save({
                'round': round_num,
                'weights': global_weights,
                'best_loss': best_loss,
                'patience_counter': patience_counter
            }, checkpoint_slake)
            print(f"  [SLAKE] Auto-saved Round {round_num} checkpoint.")

            save_round_progress_to_csv("./data/intermediate_round_logs_qwen2vl2b_no_mrag_SLAKE.csv", {
                "Num_Clients": num_clients,
                "Split_Type": split_type.upper(),
                "Alpha": alpha if split_type == 'non-iid' else "NA",
                "Round": round_num,
                "Max_Rounds": num_rounds,
                "Avg_Loss": round(avg_loss, 4),
                "Best_Loss": round(best_loss, 4) if best_loss != float('inf') else "N/A",
                "Patience_Counter": patience_counter,
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })

            if patience_counter >= patience:
                print(f"  [SLAKE] Early stopping triggered.")
                break
                
        total_train_time_rad = round(time.time() - start_train_time, 2)
        
    results_dict["Training_Stats"]["SLAKE"] = {
        "Client_Data_Contributions_Percent": contributions_rad,
        "Actual_Rounds_Run": actual_rounds,
        "Final_Average_Loss": round(final_loss, 4) if isinstance(final_loss, (int, float)) else final_loss,
        "Training_Time_Seconds": total_train_time_rad
    }
    
    shared_vlm.model.load_state_dict(global_weights, strict=False)
    print("\nEvaluating SLAKE Validation Set...")
    val_c, val_o, val_t = evaluate_dataset(shared_vlm, vqa_rad_val, evaluator, question_type=question_type)
    results_dict["Results"]["Baseline (Fed Qwen2-VL-2B No-mRAG)"]["SLAKE_Validation"] = format_scores_for_json(val_c, val_o, question_type=question_type)

    print("\nEvaluating SLAKE Test Set (Baseline Fed Qwen2-VL-2B No-mRAG)...")
    pv_c, pv_o, pv_t = evaluate_dataset(shared_vlm, vqa_rad_eval, evaluator, question_type=question_type)
    
    results_dict["Results"]["Baseline (Fed Qwen2-VL-2B No-mRAG)"]["SLAKE_Test"] = format_scores_for_json(pv_c, pv_o, question_type=question_type)
    results_dict["Results"]["Baseline (Fed Qwen2-VL-2B No-mRAG)"]["Inference_Time_Seconds"] = round(pv_t, 2)

    save_current_progress("All Experiments Completed")
    print(f"\nCOMPLETED! Evaluation metrics saved to: {json_path}")

    row = {
        "Num_Clients": num_clients,
        "Split_Type": split_type.upper(),
        "Alpha": alpha if split_type == 'non-iid' else "NA",
        "Max_Rounds": num_rounds,
        "Actual_Rounds": actual_rounds,
        "Local_Epochs": epochs,
        "Final_Avg_Loss": round(final_loss, 4) if isinstance(final_loss, (int, float)) else final_loss,
        "Training_Time_Sec": total_train_time_rad,
        "Val_Closed_Acc": round(val_c.get('Accuracy', 0) * 100, 1) if question_type in ["all", "closed"] else "N/A",
        "Val_Closed_F1": round(val_c.get('F1-Score', 0) * 100, 1) if question_type in ["all", "closed"] else "N/A",
        "Val_Open_BLEU": round(val_o.get('BLEU', 0) * 100, 1) if question_type in ["all", "open"] else "N/A",
        "Val_Open_ROUGE_L": round(val_o.get('ROUGE-L', 0) * 100, 1) if question_type in ["all", "open"] else "N/A",
        "Test_Closed_Acc": round(pv_c.get('Accuracy', 0) * 100, 1) if question_type in ["all", "closed"] else "N/A",
        "Test_Closed_F1": round(pv_c.get('F1-Score', 0) * 100, 1) if question_type in ["all", "closed"] else "N/A",
        "Test_Open_BLEU": round(pv_o.get('BLEU', 0) * 100, 1) if question_type in ["all", "open"] else "N/A",
        "Test_Open_ROUGE_L": round(pv_o.get('ROUGE-L', 0) * 100, 1) if question_type in ["all", "open"] else "N/A",
        "Inference_Time_Sec": round(pv_t, 2)
    }
    save_result_to_csv(csv_path, row)

    if 'clients' in locals():
        del clients
    del client_datasets_rad
    del shared_vlm
    clear_memory()

    return results_dict


def main():
    k_list = [2, 3, 4, 5]
    num_rounds = 5
    epochs = 1
    alpha_list = [0.1, 0.5]
    question_type = "all"
    max_samples = None
    split_type = "non-iid"
    csv_path = "./data/summary_results_clients_qwen2vl2b_no_mrag_SLAKE.csv"

    pending_runs = [
        (k, alpha)
        for alpha in alpha_list
        for k in k_list
        if not is_experiment_in_csv(csv_path, k, split_type, alpha)
    ]
    if not pending_runs:
        print(f"[SKIP] All experiments for K={k_list}, Alpha={alpha_list} already recorded in {csv_path}.")
        return

    precomputed = prepare_slake_dataset()

    for k, alpha in pending_runs:
        print("\n" + "="*80)
        print(f"   STARTING EXPERIMENT LOOP (SLAKE QWEN2-VL-2B NO mRAG): K = {k} CLIENTS | SPLIT = {split_type.upper()} | ALPHA = {alpha}")
        print("="*80)
        run_federated_simulation(
            num_clients=k,
            num_rounds=num_rounds,
            epochs=epochs,
            split_type=split_type,
            alpha=alpha,
            question_type=question_type,
            max_samples=max_samples,
            csv_path=csv_path,
            precomputed=precomputed
        )

    print(f"\n==================================================================")
    print(f"   ALL SLAKE QWEN2-VL-2B NO-mRAG EXPERIMENTS (K=2..5, ALPHA=0.1 & 0.5) COMPLETED!")
    print(f"   Summary CSV saved at: {csv_path}")
    print(f"==================================================================")


if __name__ == "__main__":
    main()
