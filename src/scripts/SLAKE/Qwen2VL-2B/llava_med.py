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
import faiss
import csv
import numpy as np
from PIL import Image
from datasets import load_dataset, Dataset, concatenate_datasets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, get_peft_model_state_dict
from sklearn.metrics import f1_score
from transformers import LlavaForConditionalGeneration, AutoProcessor
import open_clip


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


# --- src/rag_system/vector_db.py ---
class MedicalRetriever:
    def __init__(self, dataset_name=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dataset_name = dataset_name
        self.index = faiss.IndexFlatIP(1024)
        self.metadata = []

    def build_index(self, dataset, biomed_model, preprocess, tokenizer, batch_size=32):
        embeds = self._encode_dataset(dataset, biomed_model, preprocess, tokenizer, batch_size=batch_size)
        self.index.add(embeds)
        for item in dataset:
            self.metadata.append({"question": item['question'], "answer": item['answer']})
        return embeds

    def build_index_from_embeds(self, dataset, embeds):
        base_embeds = np.asarray(embeds, dtype=np.float32)
        self.index.add(base_embeds)
        for item in dataset:
            self.metadata.append({"question": item['question'], "answer": item['answer']})
        return base_embeds

    def compute_queries(self, query_dataset, biomed_model, preprocess, tokenizer, batch_size=32):
        return self._encode_dataset(query_dataset, biomed_model, preprocess, tokenizer, batch_size=batch_size)

    def _encode_dataset(self, dataset, biomed_model, preprocess, tokenizer, batch_size=32):
        embeds = []
        total = len(dataset)
        for start in range(0, total, batch_size):
            batch_items = [dataset[i] for i in range(start, min(start + batch_size, total))]
            img_inps = torch.stack([preprocess(item['image'].convert('RGB')) for item in batch_items]).to(self.device)
            txt_inps = tokenizer([str(item['question']) for item in batch_items]).to(self.device)
            with torch.no_grad():
                img_f = biomed_model.encode_image(img_inps)
                txt_f = biomed_model.encode_text(txt_inps)
                img_f = img_f / img_f.norm(dim=-1, keepdim=True)
                txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
                comb = torch.cat([img_f, txt_f], dim=-1)
                comb = comb / comb.norm(dim=-1, keepdim=True)
                embeds.append(comb.cpu().numpy())
        return np.vstack(embeds).astype(np.float32) if embeds else np.empty((0, 1024), dtype=np.float32)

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


# --- src/models/llava_med_llm.py ---
class LLaVAMedVQA:
    def __init__(self, model_id="llava-hf/llava-1.5-7b-hf", use_4bit=False):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = model_id
        self.use_4bit = use_4bit and self.device == "cuda"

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

        print(f"[LLaVA-Med] Loading {model_id} ({'4-bit' if self.use_4bit else str(torch_dtype)})...")
        self.model = LlavaForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
        if not self.use_4bit:
            self.model.to(self.device)

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @staticmethod
    def build_prompt_text(question: str, context: str = "") -> str:
        prompt_text = (
            "You are a precise medical AI assistant. "
            "Analyze the medical image and use the retrieved clinical reference cases carefully.\n\n"
        )
        if context:
            prompt_text += f"Retrieved Knowledge:\n{context}\n\n"
        prompt_text += (
            f"Question: {question}\n\n"
            "Instructions:\n"
            "- Output ONLY the short answer word or phrase (1-3 words max).\n"
            "- For yes/no questions, output strictly 'yes' or 'no'.\n"
            "- Do NOT output complete sentences or explanations."
        )
        return prompt_text

    def build_user_prompt(self, question: str, context: str = "") -> str:
        return f"USER: <image>\n{self.build_prompt_text(question, context)}\nASSISTANT:"

    def predict(self, question: str, image: Image.Image, context: str = "") -> str:
        return self.predict_batch([question], [image], [context], batch_size=1)[0]

    def predict_batch(self, questions, images, contexts, batch_size=4, max_new_tokens=30):
        orig_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        results = []
        try:
            for start in range(0, len(questions), batch_size):
                batch_q = questions[start:start + batch_size]
                batch_imgs = [img.convert("RGB") for img in images[start:start + batch_size]]
                batch_ctx = contexts[start:start + batch_size]
                batch_texts = [self.build_user_prompt(q, ctx) for q, ctx in zip(batch_q, batch_ctx)]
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
    def __init__(self, client_id, local_dataset, rag_contexts, initial_weights):
        self.client_id = client_id
        self.local_dataset = local_dataset
        self.rag_contexts = rag_contexts
        self.lora_weights = {k: v.clone() for k, v in initial_weights.items()}

    def train_local(self, shared_vlm: LLaVAMedVQA, epochs=1, batch_size=2):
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
        accumulation_steps = 2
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
                        context = self.rag_contexts[idx]

                        prompt_text = shared_vlm.build_user_prompt(question, context)
                        eos_tok = tokenizer.eos_token or "</s>"
                        suffix_text = f" {answer}{eos_tok}"
                        full_text = prompt_text + suffix_text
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


def evaluate_dataset(shared_vlm: LLaVAMedVQA, dataset, rag_contexts, evaluator, question_type="all", batch_size=4):
    shared_vlm.model.eval()
    closed_preds, closed_refs, open_preds, open_refs = [], [], [], []
    start_infer_time = time.time()

    questions, images, contexts, refs, is_closed_list = [], [], [], [], []
    for i, sample in enumerate(dataset):
        ground_truth = str(sample['answer']).lower().strip()
        is_closed = (sample.get('answer_type', '').upper().strip() == 'CLOSED') if 'answer_type' in sample and sample['answer_type'] is not None else (ground_truth in ['yes', 'no'] or len(ground_truth.split()) <= 2)
        if question_type == "open" and is_closed:
            continue
        if question_type == "closed" and not is_closed:
            continue
        questions.append(sample['question'])
        images.append(sample['image'])
        contexts.append(rag_contexts[i])
        refs.append(ground_truth)
        is_closed_list.append(is_closed)

    total = len(questions)
    print(f"    Evaluating {total} samples (batch_size={batch_size})...")
    preds = shared_vlm.predict_batch(questions, images, contexts, batch_size=batch_size, max_new_tokens=30)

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


def main():
    num_clients = 4
    epochs = 1
    num_rounds = 5
    alpha = 0.1
    question_type = "all"
    max_samples = None
    split_type = "non-iid"
    csv_path = "./data/summary_results_4-clients_llava-med_mrag_SLAKE.csv"

    print(f"\nSTARTING BASELINE FL (LLaVA-Med + mRAG - SLAKE): {num_clients} Clients | {num_rounds} Rounds | {epochs} Epoch | {split_type.upper()} | Alpha = {alpha}")

    slake = load_dataset("mdwiratathya/SLAKE-vqa-english")
    slake_full = concatenate_datasets([slake["train"], slake["validation"], slake["test"]])

    eval_seed = 42
    random.seed(eval_seed)
    slake_full_shuffled = slake_full.shuffle(seed=eval_seed)
    eval_size = min(451, int(0.2 * len(slake_full_shuffled)))
    slake_eval = slake_full_shuffled.select(range(eval_size))
    slake_train_val = slake_full_shuffled.select(range(eval_size, len(slake_full_shuffled)))

    val_size = int(0.1 * len(slake_train_val))
    slake_val = slake_train_val.select(range(val_size))
    slake_train = slake_train_val.select(range(val_size, len(slake_train_val)))
    slake_train = slake_train.add_column("_orig_idx", list(range(len(slake_train))))

    print(f"Dataset split -> Train: {len(slake_train)}, Val: {len(slake_val)}, Test: {len(slake_eval)}")

    evaluator = MedVQAEvaluator()
    server = FederatedServer()

    splitter = FederatedDataSplitter(slake_train, num_clients=num_clients, seed=42, question_type=question_type, max_samples=max_samples)
    client_datasets = splitter.split_non_iid(alpha=alpha)

    print("\n[RAG] Loading BiomedCLIP to precompute FAISS indices and contexts...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    biomed_model_name = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    biomed_model, preprocess = open_clip.create_model_from_pretrained(biomed_model_name)
    biomed_tokenizer = open_clip.get_tokenizer(biomed_model_name)
    biomed_model.to(device).eval()

    retriever_global = MedicalRetriever("global")
    train_embeds = retriever_global.build_index(slake_train, biomed_model, preprocess, biomed_tokenizer)
    eval_queries = retriever_global.compute_queries(slake_eval, biomed_model, preprocess, biomed_tokenizer)
    eval_rag_contexts = [
        "\n".join([f"- Question: {c['question']}\n  Answer: {c['answer']}" for c in retriever_global.search_cases(eval_queries[i], c=3)])
        for i in range(len(slake_eval))
    ]
    val_queries = retriever_global.compute_queries(slake_val, biomed_model, preprocess, biomed_tokenizer)
    val_rag_contexts = [
        "\n".join([f"- Question: {c['question']}\n  Answer: {c['answer']}" for c in retriever_global.search_cases(val_queries[i], c=3)])
        for i in range(len(slake_val))
    ]

    del biomed_model
    clear_memory()

    client_rag_contexts = []
    for i, ds in enumerate(client_datasets):
        retriever_local = MedicalRetriever(f"client_{i}")
        local_embeds = retriever_local.build_index_from_embeds(ds, train_embeds[np.array(ds['_orig_idx'])])
        rag_ctx = []
        for j in range(len(ds)):
            cases = retriever_local.search_cases(local_embeds[j], c=3, avoid_self_idx=j)
            rag_ctx.append("\n".join([f"- Question: {c['question']}\n  Answer: {c['answer']}" for c in cases]))
        client_rag_contexts.append(rag_ctx)

    shared_vlm = LLaVAMedVQA(model_id="llava-hf/llava-1.5-7b-hf", use_4bit=False)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    shared_vlm.model = get_peft_model(shared_vlm.model, lora_config)
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        for p in shared_vlm.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()

    initial_lora_weights = {
        k: (torch.zeros(v.shape, dtype=v.dtype, device='cpu') if getattr(v, "device", None) and v.device.type == 'meta' else v.clone().cpu())
        for k, v in get_peft_model_state_dict(shared_vlm.model).items()
    }
    shared_vlm.model.load_state_dict(initial_lora_weights, strict=False)

    os.makedirs("./model_checkpoints", exist_ok=True)
    checkpoint_path = f"./model_checkpoints/lora_llava_med_slake_{num_clients}clients_{num_rounds}rounds_{epochs}epochs_{split_type}_a{alpha}.pt"

    clients = [VirtualClient(f"Hospital_{i+1}", client_datasets[i], client_rag_contexts[i], initial_lora_weights) for i in range(num_clients)]

    global_weights = initial_lora_weights
    best_loss = float('inf')
    patience, patience_counter = 3, 0
    actual_rounds = 0
    final_loss = 0.0
    start_train_time = time.time()

    for round_num in range(1, num_rounds + 1):
        print(f"  [SLAKE] Round {round_num}/{num_rounds}: Training...")
        client_weights_list, client_losses = [], []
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

        torch.save({'round': round_num, 'weights': global_weights, 'best_loss': best_loss, 'patience_counter': patience_counter}, checkpoint_path)
        if patience_counter >= patience:
            print("  [SLAKE] Early stopping triggered.")
            break

    total_train_time = round(time.time() - start_train_time, 2)

    shared_vlm.model.load_state_dict(global_weights, strict=False)
    print("\nEvaluating SLAKE Validation Set...")
    val_c, val_o, _ = evaluate_dataset(shared_vlm, slake_val, val_rag_contexts, evaluator, question_type=question_type)

    print("\nEvaluating SLAKE Test Set...")
    pv_c, pv_o, pv_t = evaluate_dataset(shared_vlm, slake_eval, eval_rag_contexts, evaluator, question_type=question_type)

    row = {
        "Num_Clients": num_clients,
        "Split_Type": split_type.upper(),
        "Alpha": alpha,
        "Max_Rounds": num_rounds,
        "Actual_Rounds": actual_rounds,
        "Local_Epochs": epochs,
        "Final_Avg_Loss": round(final_loss, 4),
        "Training_Time_Sec": total_train_time,
        "Val_Closed_Acc": round(val_c.get('Accuracy', 0) * 100, 1),
        "Val_Closed_F1": round(val_c.get('F1-Score', 0) * 100, 1),
        "Val_Open_BLEU": round(val_o.get('BLEU', 0) * 100, 1),
        "Val_Open_ROUGE_L": round(val_o.get('ROUGE-L', 0) * 100, 1),
        "Test_Closed_Acc": round(pv_c.get('Accuracy', 0) * 100, 1),
        "Test_Closed_F1": round(pv_c.get('F1-Score', 0) * 100, 1),
        "Test_Open_BLEU": round(pv_o.get('BLEU', 0) * 100, 1),
        "Test_Open_ROUGE_L": round(pv_o.get('ROUGE-L', 0) * 100, 1),
        "Inference_Time_Sec": round(pv_t, 2),
    }
    save_result_to_csv(csv_path, row)


if __name__ == "__main__":
    main()
