# MorphEvalHeb fine-tuning setups, explained

*Written 2026-12-04. It describes the code in `models_finetune/` and the `training_args.txt` files as they are
in the repository. The training data and checkpoints live on the GPU server (`/home/avramit/classifier/...`).
They are not checked here.*

**Short answers**
- **Full fine-tune or head only?** All four NeoDictaBERT setups (the binary verifier and multi-label Setups
  1–3) train every weight. No code freezes layers. Only the Gemma-2 LLM experiment trains just an adapter (LoRA).
- **Loss functions:**
  - Binary verifier: cross-entropy (two classes).
  - Setups 1–3: weighted binary cross-entropy (`BCEWithLogitsLoss` with `pos_weight`, one independent yes/no
    per error family), plus oversampling.
  - Gemma: next-token cross-entropy.
- **NLI or multi-label?**
  - Only the binary verifier is NLI-style: premise → hypothesis, entailment vs. contradiction.
  - Setups 1–3 use the same pair format but predict *which error families* are present.

**Contents**
0. What all encoder setups share
1. Binary verifier (the MorphEvalHeb score)
2. Setup 1: multi-label on article + full summary
3. Setup 2: multi-label on article + one claim
4. Setup 3: multi-label on original claim vs. corrupted claim
5. Gemma-2 9B LLM classifier (LoRA)
6. Side-by-side comparison
7. Issues found in the scripts

---

## 0. What all encoder setups share

### The model and its head
`AutoModelForSequenceClassification` on `dicta-il/neodictabert` loads `NeoBERTForSequenceClassification` from
the model's own `modeling_neobert.py` (lines 536–584):

```python
self.model      = NeoBERT(config)                         # 28 layers, hidden 768, vocab 128k, max 4096 tokens
self.dense      = nn.Linear(768, 768)                     # new, randomly initialized
self.dropout    = nn.Dropout(0.1)
self.classifier = nn.Linear(768, num_labels)              # new: 2 for binary, ~20 for multi-label

x = hidden_states[:, 0, :]      # the [CLS] token vector
x = dropout(x); x = dense(x); x = tanh(x); x = dropout(x)
logits = classifier(x)
```

- **Encoder:** about 362M parameters, pretrained by Dicta.
- **Head:** about 0.6M parameters, randomly initialized. The checkpoint was saved as a masked-language model,
  so the classification head is new.
- **Full fine-tuning.** No script sets `requires_grad=False` or freezes anything, so AdamW updates all ~363M
  weights. The head is only 0.16% of them.
- This is why every setup uses a small learning rate (2e-5) with warmup: the random head mustn't damage the
  pretrained encoder in the first updates.

### How the input pair is built
```python
tokenizer(examples["premise"], examples["hypothesis"],
          padding="max_length", max_length=data_args.max_seq_length, truncation=True)
# → [CLS] premise tokens [SEP] hypothesis tokens [SEP] [PAD] ... [PAD]
```

- **Cross-encoder:** the article and summary are read together, so every summary token can attend to every
  article token. The 768-dimensional `[CLS]` vector summarizes the whole pair.
- NeoBERT **ignores `token_type_ids`**; the model code says so in a comment. Only the `[SEP]` token separates
  premise from hypothesis.
- `truncation=True` defaults to `longest_first`, so when the pair is too long the longer text (almost always
  the article) is trimmed first. The scripts print a warning for each truncated example.
- `pad_to_max_length` defaults to True, so every example is padded to the maximum length.

### Origin of the scripts
- All four are adapted from Hugging Face's `run_xnli.py`/`run_glue.py`.
- `--language he` and `--train_language he` are left over from that and do nothing, because CSV files are
  passed explicitly.

### Hyperparameters that mean the same thing in every setup
| Argument | Meaning |
|---|---|
| `model_name_or_path` | The base model to fine-tune (`dicta-il/neodictabert`) |
| `max_seq_length` | Token budget for premise + hypothesis together; longer pairs are truncated |
| `per_device_train_batch_size` × `gradient_accumulation_steps` | Examples per GPU step × steps summed before each update = the effective batch |
| `learning_rate` | Peak AdamW learning rate |
| `num_train_epochs` | Number of passes over the training data |
| `lr_scheduler_type` | How the learning rate decays: linear (the default) or cosine |
| `warmup_steps` | Updates over which the learning rate rises from 0 to its peak |
| `weight_decay` | AdamW's decoupled L2-style penalty (0.01) |
| `max_grad_norm` | Gradient clipping (1.0), which keeps training stable on long sequences |
| `eval_strategy` / `eval_steps` | When to evaluate on validation; without `eval_strategy`, `eval_steps` does nothing |
| `save_steps` / `save_total_limit` | When to save a checkpoint / how many to keep on disk (1) |
| `load_best_model_at_end` + `metric_for_best_model` + `greater_is_better` | At the end, reload the checkpoint with the best validation metric |
| `do_train` / `do_eval` / `do_predict` | Train, then evaluate on validation, then predict on test and write predictions |
| `train_dataset_percentage` (Setups 2–3) | Fraction of the training set to use (1.0 = all) |
| `overwrite_output_dir` | Start fresh instead of resuming from a checkpoint |
| `seed` | Not set, so the default is 42 |

---

## 1. Binary verifier (the MorphEvalHeb score): a 2-class NLI classifier

**Files:** `models_finetune/bertencoderclassifiers/binaryclassifiers/mfact_original_binary_classifier.py`,
`binaryclassifiers/traning_args.txt`

### Data structure
A CSV with columns `premise, hypothesis, label`. These rows are from the benchmark file `combined.csv`; the
training CSVs on the server (`17122025/.../curroptedlevel/{train,validation,test}.csv`) should have the same
layout:

| premise (full article) | hypothesis (full summary) | label | error_types |
|---|---|---|---|
| "הכי נוח שיש: איך קונים מזרן איכותי…" (Israel Hayom) | "המאמר **לא** מציג מדריך לקניית מזרן…" | `contradiction` | `entity_date_swap,sentence_negation` |
| the same article | the reference summary, or its back-translation or paraphrase | `entailment` | (empty) |

### Labels and head
```python
raw_datasets = raw_datasets.class_encode_column("label")   # sorted alphabetically:
# 0 = "contradiction" (unfaithful), 1 = "entailment" (faithful)
config = AutoConfig.from_pretrained(..., num_labels=2)
```

### Loss
The script doesn't define one. The model's `forward` sees integer labels with `num_labels=2`, sets
`problem_type="single_label_classification"`, and applies:

```
CrossEntropyLoss(logits, label) = −log softmax(logits)[label]
```

There's no class weighting. The training set has about 1 faithful summary per 2 corrupted ones, so the
imbalance is left as it is.

### Output (the MorphEvalHeb score)
```python
scores = torch.softmax(torch.tensor(predictions), axis=1)[:, 1]   # P(entailment) = P(faithful)
```

`predictions.csv` has the columns `prob_contradiction` and `prob_entailment`.

### Hyperparameters (`traning_args.txt`) and why
| Argument | Value | Why |
|---|---|---|
| `max_seq_length` | 4096 | Fits a whole long MAFAT article (median about 1,000 words) plus the summary |
| batch × gradient accumulation | 2 × 8 = **16** | Only 2 examples of 4,096 tokens fit in GPU memory |
| `learning_rate` | 2e-5 | Standard for fully fine-tuning a BERT-style model |
| `num_train_epochs` | 2 | The paper says 1 (issue 2) |
| `warmup_steps` | 500 | Ramps the learning rate up so the random head doesn't damage the encoder |
| schedule | linear (default) | Decays the learning rate to 0 by the end |
| `weight_decay` / `max_grad_norm` | 0.01 / 1.0 | Light regularization and gradient clipping |
| `eval_steps` / `save_steps` | 500 / 500 | Evaluate and save a checkpoint every 500 updates |
| `load_best_model_at_end` + `metric_for_best_model eval_f1` | yes | Keeps the checkpoint with the best F1 on **class 1, the faithful class** |
| output dir | `neodictabert-finetuned-binary-171225` | Inference scripts load `-011225` (issue 6) |

---

## 2. Setup 1: multi-label detector on article + full summary

**Files:** `multillabelclassifier/article_summary_errortypes/mfact_train_multilabel_neo.py`, `training_args.txt`

### Data structure
- The **same CSV files as the binary verifier** (`17122025/.../curroptedlevel/`).
- This setup uses the `error_types` column instead of `label`.

### Labels become a multi-hot vector
```python
label_list = sorted(all_errors)            # built from train + validation + test
def encode_error_types(example):
    multi_hot = [0.0] * num_labels
    for tag in example["error_types"].split(","):
        multi_hot[label2id[tag.strip()]] = 1.0
    example["labels"] = multi_hot
```

`"entity_date_swap,sentence_negation"` becomes `[0,1,0,…,1,…,0]`. A faithful summary becomes all zeros.

### Head
```python
config = AutoConfig.from_pretrained(..., num_labels=num_labels,
          problem_type="multi_label_classification", id2label=..., label2id=...)
```

It's the same `[CLS]` → dense → tanh → linear head, with about 20 outputs, one independent logit per family.

### Loss: weighted BCE, computed in a custom trainer
```python
pos_weight[i] = neg_counts[i] / pos_counts[i]          # rare family → large weight
self.loss_fct = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

def compute_loss(self, model, inputs, ...):
    labels  = inputs.pop("labels").float()              # labels removed, so the model's own loss isn't used
    outputs = model(input_ids=..., attention_mask=...)
    return self.loss_fct(outputs.logits, labels)
```

For each family *i*:

```
loss_i = −[ w_i · y_i · log σ(z_i) + (1 − y_i) · log(1 − σ(z_i)) ]
```

A family present in 2% of examples gets w ≈ 49, so missing it costs about 49× more than a false alarm.

### Second imbalance fix: oversampling
```python
example_weights = mean(neg/pos of the families this example contains)
                  # examples with no error: mean over all families
sampler = WeightedRandomSampler(example_weights, num_samples=len(...), replacement=True)
```

A custom `get_train_dataloader` swaps this sampler in, which only works on a single GPU.

### Prediction and metric
`sigmoid(logit) ≥ 0.5` for each family, scored with micro-averaged precision, recall and F1 (sklearn).

### Hyperparameters
| Argument | Value | Why |
|---|---|---|
| `max_seq_length` | 4096 | Full article + full summary |
| batch × gradient accumulation | 2 × 16 = **32** | A larger effective batch stabilizes the noisier multi-label gradients |
| `learning_rate`, epochs | 2e-5, 2 | |
| schedule, `warmup_steps` | **cosine**, 500 | Cosine stays high longer, then decays smoothly |
| `eval_strategy steps`, `eval_steps` / `save_steps` | 100 / 100 | |
| `load_best_model_at_end`, `metric_for_best_model f1` | yes | Best-checkpoint selection is on |

---

## 3. Setup 2: multi-label detector on article + one claim

**Files:** `multillabelclassifier/article_summaryClaim_errortypes/mfact_train_multilabel_claim_level_neo.py`,
`training_args.txt`

### Data structure
Claim-level CSVs: training from `04122025/.../articleclaimlevel/mafat_train.csv`, validation and test from
`01122025/.../claimlevel/` (issue 7).

| premise | hypothesis | error_types |
|---|---|---|
| full article | **one** summary sentence (corrupted) | `verb_gender_swap` |
| full article | one untouched sentence | (empty) |

The script assumes the CSV is already split into claims ("Data is already at claim level - no splitting
needed").

### Code, head and loss
Identical to Setup 1: the same multi-hot encoding, weighted BCE and `WeightedRandomSampler`. The additions
are `train_dataset_percentage`, a counter for truncated examples, `script_arguments.json`, and
`predictions.csv` with a probability for every family.

### What changes and why
| Argument | Value | Why |
|---|---|---|
| `max_seq_length` | **3072** | Article + one sentence needs less than article + whole summary |
| batch × gradient accumulation | 2 × 16 = 32 | |
| cosine schedule, `warmup_steps 300` | | |
| `eval_steps 50`, `save_steps 100` | **but no `eval_strategy`** | So the model is never evaluated during training and the **last** checkpoint is kept (issue 3) |

**Why claim level:** the label applies to one sentence, so the model learns *where* the error is, not just
that the summary contains one somewhere.

---

## 4. Setup 3: multi-label on original claim vs. corrupted claim (no article)

**Files:** `multillabelclassifier/articleEvidence_summaryClaim_errorTypes/`. Data is built by
`parse_evidence_claim_level.py`; training uses `mfact_train_multilabel_evidence_claim_level.py`.

### How the data is built (what the model actually sees)
```python
for corrupted_obj in record["correctness_corrupted_summaries"]:
    for transform in corrupted_obj["transformation_list"]:
        # always: a faithful pair, the claim compared with itself
        rows.append({"premise": original_claim, "hypothesis": original_claim,
                     "error_types": "", "label": "entailment"})
        if transform.get("applied_transformations"):
            rows.append({"premise": original_claim, "hypothesis": transformed_claim,
                         "error_types": "verb_gender_swap,...", "label": "contradiction"})
```

| premise | hypothesis | error_types |
|---|---|---|
| "השר **אמר** כי…" (original claim) | "השר **אמרה** כי…" (corrupted claim) | `verb_gender_swap` |
| "השר אמר כי…" | "השר אמר כי…" (identical) | (empty) |

- Despite the folder name `articleEvidence`, **there is no article and no retrieved evidence.** The task is
  "compare two almost identical sentences and name the difference", so it measures **error typing**, not
  factuality detection.
- The paper's results section says this ("pairs of a summary claim and its original claim"); §5.2 and Fig. 4
  describe it as evidence retrieval (issue 1).
- Each claim's faithful pair is written again for every corrupted summary (up to 7 times), so the data
  contains many exact duplicates.

### Code, head and loss
The same weighted BCE and oversampling as Setups 1 and 2. The training script is the Setup 2 script, with
`test_texts` captured slightly earlier, though still too late (issue 5).

### Hyperparameters
| Argument | Value | Why |
|---|---|---|
| `max_seq_length` | **512** | Two sentences are short |
| batch × gradient accumulation | **4** × 8 = 32 | Shorter inputs fit 4 per GPU |
| epochs | 2 | The paper says 1 (issue 2) |
| cosine, warmup 300, `save_steps 300`, `eval_steps 50` | **no `eval_strategy`, no best checkpoint** | Last checkpoint kept |

**Reported result:** micro-F1 0.787 with **recall 0.945 and precision 0.674**. This fits the double imbalance
correction (issue 4).

---

## 5. Gemma-2 9B (`llmclassifiers/`): the only parameter-efficient setup, not in the paper

**Files:** `llmclassifiers/finetune_gemma2_9b_evidence.py`, `shared/parse_llm_finetune_dataset.py`,
`shared/inference_model*.py`

```python
model = FastLanguageModel.from_pretrained("unsloth/gemma-2-9b", max_seq_length=4096, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0,
          target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
```

### Training method: LoRA, not full fine-tuning
- The 9B base model is **frozen in 4-bit**.
- Only small rank-16 adapter matrices on every attention and MLP projection are trained (about 0.5% of
  parameters).
- Hence the 10× higher learning rate.

| Argument | Value |
|---|---|
| `learning_rate` | 2e-4 |
| optimizer | `adamw_8bit` |
| batch × gradient accumulation | 2 × 8 = 16 |
| epochs | 1 |
| `warmup_steps` / schedule | 50 / linear |
| eval / save | every 100 / 1,000 steps, best checkpoint by `eval_loss` |
| validation subset | 5% of the eval set |
| seed | 3407 |

### Data
This setup actually uses **retrieved evidence**:
- `extract_context_with_claim()` embeds the original claim and every article sentence;
- it keeps the original claim plus up to 2 article sentences above a cosine-similarity threshold, dropping
  near-duplicates.

Each sample is formatted as a prompt (mixed 50% Gemma, 35% Alpaca and 15% ChatML formats):

```
CONTEXT: <original claim + 1–2 similar article sentences>
CORRUPTED_CLAIM: <claim>
→ {"error_type": "verb_gender_swap", "corrupted_claim": "...", "context": [...]}
```

Faithful samples (`POSITIVE_SAMPLES_MODE = "all_untouched"`) output `"error_type": "no_error"`.

### Loss
`SFTTrainer` uses next-token cross-entropy over the **whole text, prompt included**. The script doesn't mask
the prompt, so the model also learns to reproduce the article context, not just the answer.

---

## 5b. Why the encoders train all their weights instead of only the head

**Short answer: the reason isn't recorded.** `docs/classifier_models_docs.md` says every weight is trained
("Whole model fine-tuned … No layer freezing") but not why.

**Most likely reason: it was the default.** All four scripts are adapted from Hugging Face's
`run_xnli.py`/`run_glue.py`, which train every weight unless code is added to freeze layers. None of these
scripts adds any. So full fine-tuning was probably inherited, not chosen against alternatives.

**Is it the right choice? Probably, but untested.**

Arguments for it:
1. **It's the standard recipe** for the fact checkers this work compares against (FactCC, mFACT, AlignScore,
   MiniCheck, FactCG all fine-tune the whole encoder), which keeps the comparison fair.
2. **The model is small enough.** 363M parameters fit on one 48 GB GPU at 4,096 tokens with batch 2, so
   LoRA's main benefit, saving memory, isn't needed. It *is* needed for Gemma-2 9B, which is why that setup
   uses 4-bit QLoRA.
3. **There's enough data**, and the conservative settings (learning rate 2e-5, warmup, 1–2 epochs, weight
   decay) limit overfitting.
4. **The pretrained `[CLS]` vector doesn't hold the answer.** The head reads only `[CLS]`, and in Exp. 20 a
   linear probe on the **base** model's `[CLS]` separates faithful from corrupted at only **0.60–0.73** (any
   layer), against **0.96** for the fine-tuned model (layers 16–20). So a head-only classifier on `[CLS]` is
   likely to do poorly.

What weakens argument 4:
- **The pretrained model does see the change.** In the same experiment, a probe on the base model's
  *averaged summary tokens* reaches about **0.95** from layer 8 (Exp. 21 shows the same). A frozen encoder
  with a head that averages tokens instead of reading `[CLS]` might therefore do well.
- **Exp. 20 ran on a smaller task.** It used 740 sentence-level units with their article, not the full
  article-plus-summary task.
- So the evidence shows that a head on `[CLS]` alone is probably not enough. It does not show that full
  fine-tuning is required.

**Costs:**
- Each setup saves a full 363M checkpoint.
- The model can forget some general language ability. That doesn't matter here: it is only used as a
  classifier.

**How to settle it (missing ablation, guideline #P024).** Train the binary verifier on the same data four
ways and compare AUC:
1. frozen encoder, head on `[CLS]`;
2. frozen encoder, head on mean-pooled tokens;
3. LoRA on the encoder;
4. full fine-tuning.

**Suggested thesis wording until then:** "We follow the standard full fine-tuning recipe used by the compared
fact checkers; a head-only or LoRA ablation is left to future work."

---

## 6. Side-by-side comparison

| | Binary | Setup 1 | Setup 2 | Setup 3 | Gemma |
|---|---|---|---|---|---|
| Task | NLI: faithful vs. unfaithful | which families (summary) | which families (claim) | which families (claim pair) | generate JSON with the error type |
| premise → hypothesis | article → summary | article → summary | article → claim | original claim → corrupted claim | prompt (evidence + claim) |
| Labels | 2 classes, softmax | multi-hot ~20, sigmoid | same | same | text |
| Loss | cross-entropy | BCE + `pos_weight` + oversampling | same | same | causal-LM cross-entropy |
| What is trained | all 363M (full) | all (full) | all (full) | all (full) | LoRA only, 4-bit base |
| Max tokens | 4096 | 4096 | 3072 | 512 | 4096 |
| Effective batch | 16 | 32 | 32 | 32 | 16 |
| Learning rate / schedule | 2e-5 / linear | 2e-5 / cosine | 2e-5 / cosine | 2e-5 / cosine | 2e-4 / linear |
| Warmup | 500 | 500 | 300 | 300 | 50 |
| Epochs (args file) | 2 | 2 | 2 | 2 | 1 |
| Best checkpoint | yes (faithful-class F1) | yes (micro-F1) | **no** | **no** | yes (eval loss) |
| Precision | fp32 | fp32 | fp32 | fp32 | 4-bit base + LoRA |
| In the paper | yes, as the score | yes | yes | yes (results reported) | no |

---

## 7. Issues found in the scripts

Most important first.

1. **Setup 3 has no evidence.** The data is an original-claim vs. corrupted-claim pair. §5.2 and Fig. 4 of
   the paper describe "claim + top-k retrieved evidence"; only the Gemma setup actually retrieves evidence.
2. **Epochs don't match.** The argument files say 2 for the binary verifier and Setup 3; the paper says 1.
   - For the binary verifier, the best checkpoint may be from epoch 1. Check `best_model_checkpoint` in
     `trainer_state.json` on the server.
   - For Setup 3 there's no best-checkpoint selection, so either the file isn't the one used or the paper is
     wrong.
3. **Setups 2 and 3 never evaluate during training.** Without `eval_strategy`, `eval_steps` does nothing and
   the last checkpoint is kept.
4. **Imbalance is corrected twice** (`pos_weight` plus `WeightedRandomSampler`). This over-predicts families,
   which matches recall 0.945 vs. precision 0.674. Use one of the two, or tune per-family thresholds on
   validation instead of 0.5.
5. **Empty `ground_truth_error_types` — fixed 2026-12-04 in the Setup 2 and Setup 3 scripts.**
   - **Cause:** `test_texts` was collected after the `encode_error_types` map, which had already removed
     the `error_types` column.
   - **Fix:** `test_texts` is now captured before that map. `ground_truth_error_types` is written from the
     `labels` returned by `trainer.predict()`, and a warning is printed if the raw string disagrees.
   - Per-family F1 needs one predict-only run per setup, not retraining.
6. **Model versions differ.** The binary argument file writes `...-binary-171225`; the inference scripts
   load `...-binary-011225`. Confirm which one produced the paper's numbers.
7. **Setup 2 mixes dataset builds** (train `04122025`, val/test `01122025`). Check that no article
   (`doc_id`) appears in both train and test.
8. **Sampler edge cases.**
   - Faithful rows get the mean imbalance ratio over all families, so they are oversampled about as much as
     rare-family examples.
   - The label list is built from train + validation + test. A family with 0 positives in train makes its
     weight `inf`.
9. **Slow and wasteful settings.**
   - Padding to 4,096 tokens on every example, full fp32 precision, and `trainer.predict` run twice in the
     binary script.
   - Adding `--bf16 --pad_to_max_length False --group_by_length` would likely make training several times
     faster.
10. **Reproducibility.**
    - Only seed 42, so there's no variance across seeds.
    - `evaluation_strategy` in the binary argument file is the old argument name; newer `transformers`
      versions removed it (it is now `eval_strategy`).
    - The custom dataloader works on a single GPU only.
11. **The old script `_original.py`** splits summaries on `.!?` but gives every sentence all of the summary's
    error types, so faithful sentences get error labels. Make sure no reported result came from it.
