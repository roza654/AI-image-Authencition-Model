# Hybrid Deepfake Detector — Training Report

This document describes **repository layout**, **training** (`train.py`), **optional adapter fine-tuning** (`finetune_target.py`), and **inference** (`hybrid_preprocess.py`, `predict_core.py`, `predict.py`, `ui.py`) as they exist in the codebase.

---

## 1. Purpose

You train a **binary classifier**: **Real vs Fake**. The network outputs a single **sigmoid** value, interpreted as **P(real)** (see class indices below). At inference, `predict.py` compares **P(real)** to a **fake threshold** and may apply **simple cue rules** on top of the model.

---

## 2. Repository Structure (Training-Relevant)

| Piece | Role |
|--------|------|
| **`Dataset/`** | Root for `flow_from_directory` (default **`--train-dir Dataset`**). **Immediate subfolders = class names** (e.g. `FAKE/`, `Real/` or `REAL/`). Keras does **not** merge nested tool folders into one class—keep fakes **flat** under one class folder. |
| **`hybrid_preprocess.py`** | Shared **FFT branch** and **5 forensic cues** from RGB; **`bottom_right_sparkle_score`** for hi-res sparkle (used in predict path). Must stay aligned between **train** and **predict**. |
| **`train.py`** | Builds the multi-input model, data pipelines, **stage 1 (+ optional stage 2)** training, saves best **`deepfake_model.keras`** (by `val_loss`). |
| **`finetune_target.py`** | Optional: attaches a small **adapter head** after `dropout_3` when the base model’s logits are saturated—trains only that head on target fakes + real pool. |
| **`predict_core.py`** | Loads `.keras`, builds RGB + FFT + cues (training resolution), optional **hi-res** cues, runs **model.predict**, then **heuristic rules** (watermark / cartoon) before thresholding. |
| **`predict.py`** | CLI: image path, `--model`, `--fake-threshold`, `--print-cues`, watermark/sparkle-related flags (some are passed through for API compatibility; see §11). |
| **`ui.py`** | Flask app: upload → `run_predict` → `templates/index.html`. |
| **`scripts/setup_fake_dataset_folders.py`** | Creates **`Dataset/FAKE`**, **`Dataset/_staging_fake_by_tool/<tool>/`**, optional legacy `Dataset/Train/...` dirs. |
| **`scripts/sync_staging_fakes_to_FAKE.py`** | Flattens staged fakes into **`Dataset/FAKE/`** with filename prefixes. |

**Primary training artifact:** `deepfake_model.keras` (best checkpoint by validation loss).

---

## 3. Data Flow (High Level)

```mermaid
flowchart LR
  subgraph disk [On disk]
    D[Dataset / class folders]
  end
  subgraph keras [Keras]
    IDG[ImageDataGenerator]
    Flow[flow_from_directory]
  end
  subgraph hybrid [Your code]
    HG[HybridGenerator]
    FFT[fft_branch_from_rgb]
    CUE[forensic_cues_from_rgb]
  end
  subgraph model [Model]
    M[3 inputs → fusion → sigmoid]
  end
  D --> IDG --> Flow --> HG
  HG --> FFT
  HG --> CUE
  HG --> M
```

1. Images live under **`Dataset/<class_name>/`** (exact names depend on your folders; see printed **Class mapping**).
2. **`ImageDataGenerator`** rescales to **[0, 1]** and uses **`validation_split`** (default **0.2**; **`--demo`** uses **0.15** unless overridden).
3. **`HybridGenerator`** wraps each batch: RGB → **FFT** + **cues** → **dict** `rgb_input`, `fft_input`, `cue_input` + binary labels.
4. Optionally **`CappedSequence`** wraps train/val sequences to use only the **first N batches per epoch** (`--max-train-batches`, `--max-val-batches`) for faster experiments.

---

## 4. `train.py` Command-Line Interface

| Flag | Effect |
|------|--------|
| **`--demo`** | Fast run: default **2** head epochs, **`--epochs-fine 0`**, batch **48**, **`max_train_batches=200`**, **`max_val_batches=80`**, **`validation_split=0.15`**, **`BinaryCrossentropy`** (stable loss), **`mixed_float16`** if a **GPU** is visible (unless `--no-mixed-precision`). |
| **`--train-dir`** | Dataset root (default `Dataset`). |
| **`--model-path`** | Where to save the best model (default `deepfake_model.keras`). |
| **`--batch-size`** | Override batch size. |
| **`--epochs-head`** | Stage 1 epoch count. |
| **`--epochs-fine`** | Stage 2 **additional** epochs (**0** skips fine-tune entirely). |
| **`--max-train-batches` / `--max-val-batches`** | Cap steps per epoch (demo sets these; full training leaves default **unlimited**). |
| **`--validation-split`** | Holdout fraction for validation. |
| **`--no-mixed-precision`** | Disables mixed precision even in `--demo`. |

After startup, the script prints **`Class mapping`** and **`Steps per epoch`** (train/val lengths, caps, batch size). **Steps per epoch = number of batches** Keras runs each epoch—large folders → many steps; caps shrink that for smoke tests.

---

## 5. Constants (Defaults When Not Overridden by CLI)

| Symbol | Default | Meaning |
|--------|---------|---------|
| `IMG_SIZE` | 224 | Spatial size for the model RGB/FFT inputs. |
| `BATCH_SIZE` | 24 | Non-demo batch size. |
| `EPOCHS_HEAD` | 10 | Stage 1 max epochs. |
| `EPOCHS_FINE_TUNE` | 15 | Stage 2 **extra** epochs (after stage 1), if `--epochs-fine` > 0. |
| `TRAIN_DIR` | `"Dataset"` | Default `--train-dir`. |
| `MODEL_PATH` | `"deepfake_model.keras"` | Default `--model-path`. |

**Class indices:** Folder names are sorted alphabetically, so **`FAKE` is typically class 0** and **`REAL` / `Real` is class 1**—**always confirm** with the printed mapping. **`class_weight = {0: 1.0, 1: 2.0}`** up-weights label **1** (the higher index after sorting).

---

## 6. Augmentation and Splits

### Training (`train_datagen`)

- Rescale **÷ 255**
- **`validation_split`** as set by CLI (0.2 or 0.15 in demo)
- Rotation ±25°, zoom, horizontal flip, width/height shift

### Validation (`val_datagen`)

- Rescale only; **`shuffle=False`** on the validation flow for stable metrics.

---

## 7. Hybrid Inputs (Must Match at Inference)

### RGB (`rgb_input`)

- Shape **(N, 224, 224, 3)**, values **[0, 1]**.
- **EfficientNetV2-B0**, ImageNet weights, no top.

### FFT (`fft_input`)

- Grayscale → **2D FFT magnitude** → **log1p** → **per-image min–max** normalize → one channel.
- Shape **(N, 224, 224, 1)**.

### Cues (`cue_input`)

- **`forensic_cues_from_rgb`**: **5** scalars per image—smoothness, high-frequency norm, brightness skew, bottom-right **watermark-like** cue, mean saturation.
- Shape **(N, 5)**.

---

## 8. Model Architecture (Summary)

Three branches → **concatenate** with fixed scalings **rgb×0.5, fft×1.0, cue×1.5** → **Dense(128) + Dropout** → **Dense(1, sigmoid)**.

- Fusion output uses **`dtype="float32"`** on the final **Dense** so the sigmoid stays numerically stable under **mixed precision** training.
- Stage 1: **EfficientNet frozen**. Stage 2 (if enabled): backbone **trainable** except **all but last 50 layers** frozen; lower LR (**3e-5**).

---

## 9. Loss, Optimizer, Class Imbalance

| Mode | Loss |
|------|------|
| **Default training** | **`BinaryFocalCrossentropy()`** |
| **`--demo`** | **`BinaryCrossentropy()`** (often more stable for short runs) |

**Metrics:** `accuracy`, `AUC`.  
**Optimizer:** Adam **2e-4** (stage 1), **3e-5** (stage 2). With mixed precision, **`LossScaleOptimizer`** wraps Adam.  
**Class weights:** `{0: 1.0, 1: 2.0}` as above.

---

## 10. Callbacks

All monitor **`val_loss`**:

1. **`EarlyStopping`** — **`patience=5`** in full training, **`patience=2`** in **`--demo`**; **`restore_best_weights=True`**.
2. **`ModelCheckpoint`** — saves **`--model-path`** when `val_loss` improves.
3. **`ReduceLROnPlateau`** — factor **0.5**, **`patience=2`** (full) or **`patience=1`** (demo), **`min_lr=1e-7`**.

Training ends early if stopping triggers; the **best** weights are in the saved `.keras` file.

---

## 11. Training Timeline (Chronological)

1. Parse args; optionally enable **mixed precision** (demo + GPU).
2. Build **train/val** flows + **`HybridGenerator`** (+ optional **`CappedSequence`**).
3. Build model; **compile** with chosen loss.
4. **Stage 1:** `model.fit` for **`epochs_head`**.
5. **Stage 2:** If **`epochs_fine > 0`**, unfreeze backbone partially, recompile, continue **`fit`** from **`initial_epoch = len(stage1.history["loss"])`** up to **`initial_epoch + epochs_fine`**. If **`epochs_fine == 0`**, stage 2 is skipped (demo default).
6. **`load_model(model_path)`** and **`evaluate(val)`** — reports final metrics from the **best checkpoint**, not necessarily the last in-memory weights.

---

## 12. Inference: `predict_core.run_predict`

1. **Load** `deepfake_model.keras` (or **`model_path`**), **`compile=False`**.
2. **RGB** at model input size; **FFT** and **cues** from that tensor; **model prediction** → **`p_real_model`**.
3. **Hi-res** pass (longest side capped by **`cue_max_side`**, default 960): cues again + **`bottom_right_sparkle_score`** (exposed as **`sparkle_br`** in results for CLI/UI).
4. **Rules** (unless **`no_watermark_rule`**):
   - **Watermark:** if **model-res** watermark cue **> 0.08** or **hi-res** watermark cue **> 0.04** → forced **Fake** with high **P(fake)**.
   - **Cartoon:** if **smoothness > 0.55** and **high-frequency cue < 0.25** → **Fake**.
5. Otherwise **neural decision:** **Fake** if **`p_real < fake_threshold`** (default in **`predict.py`** is **`--fake-threshold 0.65`**).

**Note:** `predict.py` also defines **`--watermark-min`**, **`--sparkle-min`**, **`--br-neural-guard`**, **`--always-br-heuristic`**, and **`--gemini`** and passes some of them into **`run_predict`**. The **current** `predict_core` logic uses **fixed** watermark thresholds in the rule block and does **not** branch on sparkle min or neural guard. Align `predict_core` with those CLI knobs if you need them wired.

---

## 13. User Entry Points

- **CLI:** `python3 predict.py [IMAGE] [--image path] [--model ...] [--fake-threshold ...] [--print-cues] [-q]`
- **Web:** `python3 ui.py` — uploads to **`static/uploads/`**, shows label and scores in **`templates/index.html`**.

Dependencies are split roughly into **`requirements-ml.txt`** / **`requirements-ui.txt`** (install what you need for train vs UI).

---

## 14. Optional: `finetune_target.py`

When the saved hybrid model has **saturated sigmoid** (tiny gradients on the original head), this script:

- Loads the base **`deepfake_model.keras`**
- Builds a **frozen** trunk up to **`dropout_3`**
- Adds **LayerNormalization** + **`adapt_head`** (**Dense(1, sigmoid, float32)**)
- Trains with **`GradientTape`** + **binary crossentropy** on batches mixing **target fake** paths and a **real** image glob

Example: `python3 finetune_target.py --targets path/to/fake.jpg --steps 300`

Requires layer name **`dropout_3`** to exist (fusion dropout before the final Dense in the architecture built by `train.py`).

---

## 15. Dataset Workflow (Fakes by Tool)

1. Run **`python3 scripts/setup_fake_dataset_folders.py`** to create **`Dataset/FAKE`** and **`Dataset/_staging_fake_by_tool/<tool>/`**.
2. Drop exports into the right staging subfolder.
3. Run **`python3 scripts/sync_staging_fakes_to_FAKE.py`** to copy into a **flat** **`Dataset/FAKE/`** with prefixes.
4. Point **`train.py`** at the parent of your class folders (default **`Dataset`** with **`FAKE`** + real folder side by side).

---

## 16. Checklist Before Training

- [ ] **`Dataset/`** (or `--train-dir`) has exactly the **two class folders** you intend, with images inside.
- [ ] Read **`Class mapping:`** and confirm **`class_weight`** matches your goal (which label is doubled).
- [ ] Same environment for **train** and **predict** (Keras 3 / TF versions affect loading `.keras`).
- [ ] For a quick sanity check: **`python3 train.py --demo`** then **`python3 predict.py --print-cues`** on a few known real/fake images.

---

*Updated to match `train.py`, `predict_core.py`, `predict.py`, `ui.py`, `finetune_target.py`, and dataset scripts in this repository.*
