"""
compare_models.py — Benchmark Teacher (Llama-3) vs Student (Mistral-7B) on ITSM tasks.

Metrics measured:
  • Accuracy:          % of incidents where the predicted action matches ground truth.
  • Latency (P50/P95): Median and 95th-percentile inference time in milliseconds.
  • Token throughput:  Tokens generated per second.
  • Token cost:        Estimated cost per 1000 incidents at OpenAI/HuggingFace pricing.
  • Action distribution: How often each tool is chosen (reveals escalation bias).
"""

from __future__ import annotations

import json
import logging
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from rich.console import Console
from rich.table import Table
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)
console = Console()

# ---------------------------------------------------------------------------
# Model pricing (USD per 1M tokens) — update as providers change pricing
# ---------------------------------------------------------------------------
PRICING: Dict[str, Dict[str, float]] = {
    "meta-llama/Meta-Llama-3-8B-Instruct": {
        "input": 0.20,   # $/1M input tokens (Groq / Together.AI pricing as of 2024)
        "output": 0.60,
    },
    "mistralai/Mistral-7B-Instruct-v0.2": {
        "input": 0.10,
        "output": 0.30,
    },
    "gpt-4o": {
        "input": 5.00,
        "output": 15.00,
    },
    "gpt-4o-mini": {
        "input": 0.15,
        "output": 0.60,
    },
}

ACTIONS = ["close_ticket", "update_ticket", "escalate_ticket", "notify_manager"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkSample:
    """A single evaluation sample with ground-truth label."""
    incident: Dict[str, Any]
    ground_truth_action: str
    sop_context: str = ""


@dataclass
class ModelResult:
    """Aggregated results for one model across all benchmark samples."""
    model_name: str
    predictions: List[str] = field(default_factory=list)
    latencies_ms: List[float] = field(default_factory=list)
    input_tokens: List[int] = field(default_factory=list)
    output_tokens: List[int] = field(default_factory=list)
    errors: int = 0

    @property
    def accuracy(self) -> float:
        if not self.predictions:
            return 0.0
        # This is computed externally since we need ground truth
        return 0.0

    @property
    def p50_latency(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return statistics.median(self.latencies_ms)

    @property
    def p95_latency(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_lats = sorted(self.latencies_ms)
        idx = int(0.95 * len(sorted_lats))
        return sorted_lats[min(idx, len(sorted_lats) - 1)]

    @property
    def total_input_tokens(self) -> int:
        return sum(self.input_tokens)

    @property
    def total_output_tokens(self) -> int:
        return sum(self.output_tokens)

    def estimated_cost_usd(self, n_incidents: int = 1000) -> float:
        """Extrapolate cost per N incidents based on average token counts."""
        if not self.input_tokens:
            return 0.0
        pricing = PRICING.get(self.model_name, {"input": 0.5, "output": 1.5})
        avg_in = sum(self.input_tokens) / len(self.input_tokens)
        avg_out = sum(self.output_tokens) / len(self.output_tokens)
        cost_per_incident = (avg_in * pricing["input"] + avg_out * pricing["output"]) / 1_000_000
        return cost_per_incident * n_incidents


# ---------------------------------------------------------------------------
# Local model inference runner
# ---------------------------------------------------------------------------

class LocalModelRunner:
    """
    Wraps a HuggingFace causal LM pipeline for benchmark inference.
    """

    def __init__(self, model_name: str, device: str = "auto") -> None:
        self.model_name = model_name
        logger.info("Loading model for benchmarking: %s", model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )
        self.tokenizer = tokenizer
        self.pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            do_sample=False,            # Greedy decoding for deterministic benchmarks
            return_full_text=False,
        )

    def infer(self, prompt: str) -> tuple[str, int, int]:
        """
        Run inference and return (response_text, input_token_count, output_token_count).
        """
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        n_input = input_ids.shape[-1]

        output = self.pipe(prompt)
        response = output[0]["generated_text"]
        n_output = len(self.tokenizer.encode(response))

        return response, n_input, n_output


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

class ModelComparison:
    """
    Runs the same benchmark samples through multiple models and produces a
    comparison table.
    """

    def __init__(self, samples: List[BenchmarkSample]) -> None:
        self.samples = samples

    def run_benchmark(
        self,
        model_name: str,
        runner: Optional[LocalModelRunner] = None,
        mock: bool = False,
    ) -> ModelResult:
        """
        Run all benchmark samples through a model and collect metrics.

        Args:
            model_name:  Display name for the model.
            runner:      LocalModelRunner instance. If None and mock=False, raises.
            mock:        If True, generates synthetic benchmark data for testing.
        """
        result = ModelResult(model_name=model_name)

        for i, sample in enumerate(self.samples):
            prompt = self._build_prompt(sample)

            try:
                start = time.perf_counter()

                if mock:
                    # Simulate inference with realistic latency variability
                    import random
                    base_latency = 800 if "llama" in model_name.lower() else 400
                    time.sleep(base_latency / 1000 * 0.01)  # Scaled for testing
                    n_in, n_out = 350, 120
                    # Simulate slightly worse accuracy for student model
                    correct = sample.ground_truth_action
                    if "mistral" in model_name.lower() and random.random() < 0.12:
                        available = [a for a in ACTIONS if a != correct]
                        predicted = random.choice(available)
                    else:
                        predicted = correct
                    latency_ms = base_latency + random.gauss(0, 50)
                else:
                    if runner is None:
                        raise ValueError("runner must be provided when mock=False")
                    response, n_in, n_out = runner.infer(prompt)
                    predicted = self._extract_action(response)
                    latency_ms = (time.perf_counter() - start) * 1000

                result.predictions.append(predicted)
                result.latencies_ms.append(latency_ms)
                result.input_tokens.append(n_in)
                result.output_tokens.append(n_out)

            except Exception as exc:
                logger.error("Inference error on sample %d: %s", i, exc)
                result.errors += 1
                result.predictions.append("error")
                result.latencies_ms.append(9999)
                result.input_tokens.append(0)
                result.output_tokens.append(0)

        return result

    def compute_accuracy(self, result: ModelResult) -> float:
        """Compare predictions against ground truth labels."""
        if not result.predictions:
            return 0.0
        correct = sum(
            p == s.ground_truth_action
            for p, s in zip(result.predictions, self.samples)
        )
        return correct / len(self.samples)

    def print_comparison_table(self, results: List[ModelResult]) -> None:
        """
        Print a rich comparison table to the terminal.
        """
        table = Table(title="Model Comparison: Teacher vs Student", show_header=True, header_style="bold cyan")
        table.add_column("Metric", style="bold", width=28)

        for r in results:
            short_name = r.model_name.split("/")[-1][:20]
            table.add_column(short_name, justify="right", width=18)

        # Metrics rows
        metrics_rows = []
        accuracies = [f"{self.compute_accuracy(r)*100:.1f}%" for r in results]
        metrics_rows.append(("Accuracy (%)", accuracies))
        metrics_rows.append(("P50 Latency (ms)", [f"{r.p50_latency:.0f}" for r in results]))
        metrics_rows.append(("P95 Latency (ms)", [f"{r.p95_latency:.0f}" for r in results]))
        metrics_rows.append(("Avg Input Tokens", [
            f"{r.total_input_tokens / max(len(r.predictions),1):.0f}" for r in results
        ]))
        metrics_rows.append(("Avg Output Tokens", [
            f"{r.total_output_tokens / max(len(r.predictions),1):.0f}" for r in results
        ]))
        metrics_rows.append(("Est. Cost / 1K incidents ($)", [f"{r.estimated_cost_usd(1000):.3f}" for r in results]))
        metrics_rows.append(("Errors", [str(r.errors) for r in results]))

        for label, values in metrics_rows:
            table.add_row(label, *values)

        console.print(table)

        # Action distribution
        dist_table = Table(title="Action Distribution", show_header=True, header_style="bold magenta")
        dist_table.add_column("Action", style="bold", width=22)
        for r in results:
            dist_table.add_column(r.model_name.split("/")[-1][:20], justify="right", width=18)

        for action in ACTIONS:
            counts = []
            for r in results:
                n = r.predictions.count(action)
                pct = n / max(len(r.predictions), 1) * 100
                counts.append(f"{n} ({pct:.0f}%)")
            dist_table.add_row(action, *counts)

        console.print(dist_table)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_prompt(self, sample: BenchmarkSample) -> str:
        return (
            f"Incident: {json.dumps(sample.incident)}\n"
            f"SOP Context: {sample.sop_context[:500]}\n"
            f"Select action: close_ticket | update_ticket | escalate_ticket | notify_manager\n"
            f"Action:"
        )

    def _extract_action(self, response: str) -> str:
        """Parse action name from model response text."""
        response_lower = response.lower()
        for action in ACTIONS:
            if action.replace("_", " ") in response_lower or action in response_lower:
                return action
        return "unknown"


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Load benchmark samples and run comparison in mock mode."""
    bench_path = Path(__file__).parent.parent / "evaluation" / "benchmarks.json"
    if not bench_path.exists():
        logger.error("benchmarks.json not found at %s", bench_path)
        return

    with open(bench_path) as f:
        raw = json.load(f)

    samples = [
        BenchmarkSample(
            incident=s["incident"],
            ground_truth_action=s["expected_action"],
            sop_context=s.get("sop_context", ""),
        )
        for s in raw["samples"]
    ]

    comparison = ModelComparison(samples)

    teacher_result = comparison.run_benchmark(
        model_name="meta-llama/Meta-Llama-3-8B-Instruct",
        mock=True,
    )
    student_result = comparison.run_benchmark(
        model_name="mistralai/Mistral-7B-Instruct-v0.2",
        mock=True,
    )

    comparison.print_comparison_table([teacher_result, student_result])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
