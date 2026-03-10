"""
distill.py — Knowledge distillation: Llama-3 (Teacher) → Mistral-7B (Student).

═══════════════════════════════════════════════════════════════════════════════
MATHEMATICAL FOUNDATION OF KNOWLEDGE DISTILLATION
═══════════════════════════════════════════════════════════════════════════════

Standard cross-entropy training minimises:
    L_hard = CrossEntropy(student_logits, one_hot_labels)

One-hot labels waste the rich information in the teacher's full probability
distribution. For ITSM incident classification, if the teacher assigns:
    P("escalate") = 0.70, P("update") = 0.25, P("close") = 0.05
this tells the student that escalate and update are semantically similar for
this incident — information that a one-hot [1, 0, 0] vector destroys entirely.

TEMPERATURE SCALING — Why divide logits by T?
─────────────────────────────────────────────
softmax(logits / T) produces a softer probability distribution as T increases.
At T=1:   [0.70, 0.25, 0.05]  — confident, close to one-hot
At T=2:   [0.55, 0.33, 0.12]  — softer, reveals relative similarities
At T→∞:   [0.33, 0.33, 0.33]  — uniform (useless)

T=2.0 is the standard choice (Hinton et al., 2015) because it:
  1. Reveals similarity structure without washing it out completely.
  2. Keeps gradients stable (too high T → vanishing gradient problem).

KL DIVERGENCE LOSS
──────────────────
KL(P || Q) = Σ P(x) · log(P(x) / Q(x))
where P = teacher soft targets, Q = student predictions.

We use log_softmax(student / T) for numerical stability (avoid log(0)).

WHY MULTIPLY BY T²?
────────────────────
When backpropagating through softmax(logits / T), the gradient is scaled by
1/T. The soft loss therefore contributes T² times smaller gradients than the
hard loss at T=1. Multiplying KL_loss by T² re-scales the gradients to be
comparable in magnitude to the hard loss, ensuring both terms contribute
equally to training. (Hinton et al., 2015 — "Distilling the Knowledge in a
Neural Network", Section 2.1)

COMBINED LOSS
─────────────
L_total = α · L_soft + (1 − α) · L_hard
  α = 0.7 (weight soft labels more — the teacher signal is richer)
  L_soft = KLDivLoss(log_softmax(student/T), softmax(teacher/T)) · T²
  L_hard = CrossEntropyLoss(student_logits, ground_truth_labels)

═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, TaskType, get_peft_model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameters — all configurable via environment variables for MLOps pipelines
# ---------------------------------------------------------------------------

TEACHER_MODEL: str = os.getenv("TEACHER_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
STUDENT_MODEL: str = os.getenv("STUDENT_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")
DISTILL_TEMPERATURE: float = float(os.getenv("DISTILL_TEMPERATURE", "2.0"))
ALPHA_SOFT: float = float(os.getenv("DISTILL_ALPHA", "0.7"))  # Weight for soft loss
BATCH_SIZE: int = int(os.getenv("DISTILL_BATCH_SIZE", "4"))
MAX_SEQ_LEN: int = int(os.getenv("DISTILL_MAX_SEQ_LEN", "512"))
LEARNING_RATE: float = float(os.getenv("DISTILL_LR", "2e-4"))
NUM_EPOCHS: int = int(os.getenv("DISTILL_EPOCHS", "3"))
WARMUP_RATIO: float = float(os.getenv("DISTILL_WARMUP_RATIO", "0.1"))
GRAD_ACCUM_STEPS: int = int(os.getenv("DISTILL_GRAD_ACCUM", "8"))
OUTPUT_DIR: str = os.getenv("DISTILL_OUTPUT_DIR", "./models/student_itsm")
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# LoRA Configuration (from lora_config.py — included here for cohesion)
# ---------------------------------------------------------------------------

def get_lora_config() -> LoraConfig:
    """
    LoRA (Low-Rank Adaptation) config for Mistral-7B student model.

    Why LoRA for distillation?
      • Full fine-tuning of 7B parameters requires ~28GB VRAM (bf16).
      • LoRA freezes the base model and trains only low-rank adapter matrices.
      • r=16 means each frozen W (d×k) is approximated by BA where B∈R^{d×16}
        and A∈R^{16×k} — reducing trainable parameters by ~99%.
      • lora_alpha=32 scales the LoRA output: W_new = W_frozen + (alpha/r) * BA
        Setting alpha=2r is the standard heuristic (no re-tuning of learning rate needed).
      • Target modules: q_proj, v_proj — attention projections benefit most from adaptation.
    """
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,                           # LoRA rank — higher = more capacity but more params
        lora_alpha=32,                  # Scaling factor (alpha/r = 2.0)
        lora_dropout=0.05,              # Regularisation
        target_modules=[                # Attention + gate projections
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",                    # Don't adapt bias terms (saves params)
        inference_mode=False,
    )


# ---------------------------------------------------------------------------
# Distillation Loss
# ---------------------------------------------------------------------------

class DistillationLoss(nn.Module):
    """
    Combined soft + hard distillation loss.

    L_total = α · KL(soft_teacher || soft_student) · T² + (1−α) · CrossEntropy(student, labels)
    """

    def __init__(self, temperature: float = DISTILL_TEMPERATURE, alpha: float = ALPHA_SOFT):
        super().__init__()
        self.T = temperature
        self.alpha = alpha
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        student_logits: torch.Tensor,   # (batch, seq_len, vocab_size)
        teacher_logits: torch.Tensor,   # (batch, seq_len, vocab_size)
        labels: torch.Tensor,           # (batch, seq_len) — hard ground truth
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Returns (total_loss, component_dict) where component_dict has
        soft_loss, hard_loss for monitoring.
        """
        # ── Soft loss ──────────────────────────────────────────────────────
        # Flatten batch and sequence dimensions: (B*S, V)
        B, S, V = student_logits.shape
        student_flat = student_logits.view(-1, V)
        teacher_flat = teacher_logits.view(-1, V)

        # Temperature-scaled soft targets from teacher (probabilities)
        # Higher T → smoother distribution → richer inter-class relationships
        soft_teacher = F.softmax(teacher_flat / self.T, dim=-1)

        # Student log-probabilities at temperature T (for KL numerics)
        soft_student = F.log_softmax(student_flat / self.T, dim=-1)

        # KL divergence: measures how student distribution diverges from teacher.
        # Multiply by T² to normalise gradient magnitudes (see module docstring).
        kl = self.kl_loss(soft_student, soft_teacher) * (self.T ** 2)

        # ── Hard loss ──────────────────────────────────────────────────────
        # Standard next-token prediction loss using ground-truth labels
        # Shift labels left by 1 (causal LM convention)
        shifted_logits = student_logits[:, :-1, :].contiguous().view(-1, V)
        shifted_labels = labels[:, 1:].contiguous().view(-1)
        hard = self.ce_loss(shifted_logits, shifted_labels)

        # ── Combined ───────────────────────────────────────────────────────
        total = self.alpha * kl + (1.0 - self.alpha) * hard

        return total, {
            "loss_total": total.item(),
            "loss_soft": kl.item(),
            "loss_hard": hard.item(),
        }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ITSMDistillDataset(Dataset):
    """
    Minimal dataset wrapper for tokenised ITSM incident-response pairs.

    Each sample is:
      {
        "input_ids":      [int] — tokenised incident + SOP context
        "attention_mask": [int]
        "labels":         [int] — tokenised expected response (-100 for input tokens)
      }
    """

    def __init__(self, samples: list, tokenizer, max_length: int = MAX_SEQ_LEN):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        encoding = self.tokenizer(
            sample["prompt"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        labels = encoding["input_ids"].clone()
        # Mask the prompt tokens so loss is only computed on the response
        prompt_len = sample.get("prompt_len", 0)
        labels[0, :prompt_len] = -100   # -100 is ignored by CrossEntropyLoss

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels.squeeze(0),
        }


# ---------------------------------------------------------------------------
# Distillation Trainer
# ---------------------------------------------------------------------------

@dataclass
class DistillationConfig:
    teacher_model: str = TEACHER_MODEL
    student_model: str = STUDENT_MODEL
    temperature: float = DISTILL_TEMPERATURE
    alpha: float = ALPHA_SOFT
    batch_size: int = BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    num_epochs: int = NUM_EPOCHS
    output_dir: str = OUTPUT_DIR
    gradient_accumulation_steps: int = GRAD_ACCUM_STEPS


class DistillationTrainer:
    """
    Orchestrates the teacher→student distillation training loop.

    Training flow:
      1. Load frozen teacher (no gradients needed — saves VRAM).
      2. Load student with LoRA adapters.
      3. For each batch:
         a. Forward pass through both models.
         b. Compute combined distillation loss.
         c. Backprop through student only.
         d. Log per-step metrics.
      4. Save LoRA adapter weights after each epoch.
    """

    def __init__(self, config: Optional[DistillationConfig] = None):
        self.config = config or DistillationConfig()
        self.device = DEVICE
        logger.info("Distillation device: %s", self.device)

    def load_teacher(self) -> Tuple[Any, Any]:
        """
        Load the teacher model in eval mode with no gradient tracking.
        Using bfloat16 halves VRAM without loss of numeric stability.
        """
        logger.info("Loading teacher model: %s", self.config.teacher_model)
        tokenizer = AutoTokenizer.from_pretrained(self.config.teacher_model)
        model = AutoModelForCausalLM.from_pretrained(
            self.config.teacher_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",        # Automatically distribute across available GPUs
        )
        model.eval()
        # Freeze all teacher parameters — we never update them
        for param in model.parameters():
            param.requires_grad = False

        logger.info("Teacher loaded and frozen (%d params).", sum(p.numel() for p in model.parameters()))
        return model, tokenizer

    def load_student(self, tokenizer) -> Any:
        """
        Load the student model and attach LoRA adapters.
        Only LoRA parameters will be trained.
        """
        logger.info("Loading student model: %s", self.config.student_model)
        model = AutoModelForCausalLM.from_pretrained(
            self.config.student_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        # Attach LoRA — wraps specified modules with trainable rank-r matrices
        lora_config = get_lora_config()
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()   # Logs % of params being trained

        return model

    def train(self, train_samples: list) -> None:
        """
        Main distillation training loop.
        """
        teacher, tokenizer = self.load_teacher()
        student = self.load_student(tokenizer)

        # Ensure padding token exists (Llama/Mistral often lack it)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Dataset & DataLoader
        dataset = ITSMDistillDataset(train_samples, tokenizer)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=(self.device == "cuda"),
        )

        # Optimiser — AdamW with weight decay prevents LoRA overfitting
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, student.parameters()),
            lr=self.config.learning_rate,
            weight_decay=0.01,
        )

        # Cosine LR schedule with warmup — stabilises early training
        total_steps = len(dataloader) * self.config.num_epochs // self.config.gradient_accumulation_steps
        warmup_steps = int(total_steps * WARMUP_RATIO)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        loss_fn = DistillationLoss(
            temperature=self.config.temperature,
            alpha=self.config.alpha,
        )

        logger.info("Starting distillation training for %d epochs.", self.config.num_epochs)
        global_step = 0

        for epoch in range(self.config.num_epochs):
            student.train()
            epoch_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(dataloader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                # ── Teacher forward (no grad) ───────────────────────────
                with torch.no_grad():
                    teacher_outputs = teacher(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    )
                    teacher_logits = teacher_outputs.logits  # (B, S, V_teacher)

                # ── Student forward ─────────────────────────────────────
                student_outputs = student(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                student_logits = student_outputs.logits  # (B, S, V_student)

                # Align vocab dims if teacher/student have different vocab sizes
                min_vocab = min(student_logits.shape[-1], teacher_logits.shape[-1])
                student_logits_clipped = student_logits[..., :min_vocab]
                teacher_logits_clipped = teacher_logits[..., :min_vocab]

                # ── Loss ────────────────────────────────────────────────
                loss, components = loss_fn(student_logits_clipped, teacher_logits_clipped, labels)
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()

                epoch_loss += loss.item()

                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    # Gradient clipping prevents exploding gradients with LoRA
                    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % 10 == 0:
                        logger.info(
                            "Epoch %d | Step %d | Loss: %.4f | Soft: %.4f | Hard: %.4f | LR: %.2e",
                            epoch + 1,
                            global_step,
                            components["loss_total"],
                            components["loss_soft"],
                            components["loss_hard"],
                            scheduler.get_last_lr()[0],
                        )

            avg_loss = epoch_loss / len(dataloader)
            logger.info("Epoch %d complete. Avg loss: %.4f", epoch + 1, avg_loss)

            # Save LoRA adapter after each epoch (checkpointing)
            save_path = f"{self.config.output_dir}/epoch_{epoch + 1}"
            student.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            logger.info("Saved checkpoint: %s", save_path)

        logger.info("Distillation training complete. Final adapter saved to %s", self.config.output_dir)
