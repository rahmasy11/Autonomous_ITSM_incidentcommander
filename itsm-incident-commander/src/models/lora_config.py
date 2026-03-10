"""
lora_config.py — Centralised LoRA configuration registry.

Provides multiple named LoRA configs for different training scenarios:
  • FAST:     Low-rank, few modules — quick experimentation
  • BALANCED: Standard for ITSM distillation (r=16)
  • FULL:     High-rank, all modules — maximum adaptation capacity

Exporting these as importable objects (rather than inline dicts) ensures that
distill.py, evaluation scripts, and inference scripts all use identical configs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from peft import LoraConfig, TaskType


@dataclass
class LoRAHyperparams:
    r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: List[str]
    description: str


# ---------------------------------------------------------------------------
# Named configurations
# ---------------------------------------------------------------------------

LORA_CONFIGS: dict[str, LoRAHyperparams] = {
    "fast": LoRAHyperparams(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        description="Minimal adapter for rapid prototyping (~1M trainable params on 7B model).",
    ),
    "balanced": LoRAHyperparams(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        description="Standard config for ITSM knowledge distillation (~130M trainable params).",
    ),
    "full": LoRAHyperparams(
        r=64,
        lora_alpha=128,
        lora_dropout=0.1,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "embed_tokens", "lm_head",
        ],
        description="High-capacity adapter for maximum domain adaptation (~500M trainable params).",
    ),
}


def build_lora_config(preset: str = "balanced", task_type: str = "CAUSAL_LM") -> LoraConfig:
    """
    Build and return a PEFT LoraConfig from a named preset.

    Args:
        preset:    One of "fast", "balanced", "full".
        task_type: PEFT TaskType string. "CAUSAL_LM" for generation models.

    Returns:
        peft.LoraConfig ready to pass to get_peft_model().
    """
    if preset not in LORA_CONFIGS:
        raise ValueError(f"Unknown LoRA preset '{preset}'. Choose from: {list(LORA_CONFIGS)}")

    hp = LORA_CONFIGS[preset]
    peft_task = getattr(TaskType, task_type)

    return LoraConfig(
        task_type=peft_task,
        r=hp.r,
        lora_alpha=hp.lora_alpha,
        lora_dropout=hp.lora_dropout,
        target_modules=hp.target_modules,
        bias="none",
        inference_mode=False,
    )


def print_config_summary() -> None:
    """Print a summary table of all available LoRA configurations."""
    print(f"\n{'Preset':<12} {'r':>4} {'alpha':>6} {'dropout':>8} {'modules':>30}  Description")
    print("-" * 100)
    for name, hp in LORA_CONFIGS.items():
        modules = ",".join(hp.target_modules[:3]) + ("..." if len(hp.target_modules) > 3 else "")
        print(f"{name:<12} {hp.r:>4} {hp.lora_alpha:>6} {hp.lora_dropout:>8.2f} {modules:>30}  {hp.description[:40]}")
    print()


if __name__ == "__main__":
    print_config_summary()
