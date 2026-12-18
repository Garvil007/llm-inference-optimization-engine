"""CLI entry point.

Usage:
    python -m inference_optimizer hardware-info [--pretty]
"""

import asyncio
import json
from pathlib import Path

import typer

from inference_optimizer.backends import create_backend, load_model_config
from inference_optimizer.config import get_settings
from inference_optimizer.exceptions import InferenceOptimizerError
from inference_optimizer.hardware import detect_hardware
from inference_optimizer.logging import configure_logging, get_logger
from inference_optimizer.optimizer import OptimizerSearchConfig
from inference_optimizer.simulator import SimulatorConfig

_DEFAULT_MODEL_CONFIG = Path("configs/models/qwen2.5-0.5b-instruct.yaml")
_DEFAULT_WORKLOAD_PATH = Path("data/workloads/prompts_v1.jsonl")

app = typer.Typer(
    name="inference-optimizer",
    help="LLM Inference Optimization Engine CLI.",
    add_completion=False,
)
experiment_app = typer.Typer(help="Day 25: end-to-end automated benchmark experiment suite.")
app.add_typer(experiment_app, name="experiment")
logger = get_logger(__name__)


@app.callback()
def _bootstrap() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


@app.command("hardware-info")
def hardware_info(
    pretty: bool = typer.Option(
        True,
        "--pretty/--no-pretty",
        help="Pretty-print JSON with indentation (set --no-pretty for compact output).",
    ),
) -> None:
    """Detect and print this machine's hardware/software capabilities as JSON."""
    try:
        report = detect_hardware()
    except InferenceOptimizerError as exc:
        logger.error("hardware_detection_failed", error=str(exc))
        typer.echo(f"Hardware detection failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    payload = report.model_dump()
    indent = 2 if pretty else None
    typer.echo(json.dumps(payload, indent=indent))


@app.command("backend-status")
def backend_status(
    backend: str = typer.Option("llama-cpp", help="Backend to check: llama-cpp or vllm."),
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        _DEFAULT_MODEL_CONFIG, help="Model config YAML path."
    ),
) -> None:
    """Start a backend, run a health check against it, then shut it down."""
    asyncio.run(_run_backend_status(backend, config))


async def _run_backend_status(backend_type: str, config_path: Path) -> None:
    model_config = load_model_config(config_path)
    inference_backend = create_backend(backend_type, model_config)
    try:
        await inference_backend.start()
        status = await inference_backend.health_check()
    except InferenceOptimizerError as exc:
        logger.error("backend_status_failed", backend=backend_type, error=str(exc))
        typer.echo(f"Backend check failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        await inference_backend.stop()
    typer.echo(json.dumps(status.model_dump(), indent=2))


@app.command("generate")
def generate(
    prompt: str = typer.Argument(..., help="User prompt to send to the model."),
    backend: str = typer.Option("llama-cpp", help="Backend to use: llama-cpp or vllm."),
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        _DEFAULT_MODEL_CONFIG, help="Model config YAML path."
    ),
    stream: bool = typer.Option(
        True, "--stream/--no-stream", help="Stream tokens as they arrive."
    ),
    max_tokens: int = typer.Option(0, help="Override max_tokens (0 = use model config default)."),
    temperature: float = typer.Option(
        -1.0, help="Override temperature (negative = use model config default)."
    ),
) -> None:
    """Run one prompt-response cycle against a backend and print the result."""
    overrides: dict[str, object] = {}
    if max_tokens > 0:
        overrides["max_tokens"] = max_tokens
    if temperature >= 0:
        overrides["temperature"] = temperature
    asyncio.run(_run_generate(prompt, backend, config, stream, overrides))


async def _run_generate(
    prompt: str,
    backend_type: str,
    config_path: Path,
    stream: bool,
    overrides: dict[str, object],
) -> None:
    model_config = load_model_config(config_path)
    inference_backend = create_backend(backend_type, model_config)
    try:
        await inference_backend.start()
        if stream:
            async for chunk in inference_backend.generate_stream(prompt, **overrides):
                typer.echo(chunk, nl=False)
            typer.echo()
        else:
            result = await inference_backend.generate(prompt, **overrides)
            typer.echo(result.text)
    except InferenceOptimizerError as exc:
        logger.error("generate_failed", backend=backend_type, error=str(exc))
        typer.echo(f"Generation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        await inference_backend.stop()


@app.command("benchmark")
def benchmark(
    prompt: str = typer.Argument(..., help="Prompt to send repeatedly."),
    base_url: str = typer.Option("http://127.0.0.1:8000", help="Running API server base URL."),
    iterations: int = typer.Option(10, min=1, help="Total requests to send."),
    warmup: int = typer.Option(2, min=0, help="Leading requests excluded from aggregates."),
    tokenizer_repo: str | None = typer.Option(
        None,
        help="HF repo id for real token counts (defaults to the model config's tokenizer).",
    ),
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        _DEFAULT_MODEL_CONFIG, help="Model config YAML path (for the tokenizer default)."
    ),
    max_tokens: int = typer.Option(0, help="Override max_tokens (0 = model config default)."),
) -> None:
    """Run a sequential benchmark against a running API server and save raw
    observations + aggregate metrics to results/.
    """
    asyncio.run(
        _run_benchmark(prompt, base_url, iterations, warmup, tokenizer_repo, config, max_tokens)
    )


async def _run_benchmark(
    prompt: str,
    base_url: str,
    iterations: int,
    warmup: int,
    tokenizer_repo: str | None,
    config_path: Path,
    max_tokens: int,
) -> None:
    from inference_optimizer.benchmark import BenchmarkClient, HFTokenizerCounter
    from inference_optimizer.config import get_settings

    repo_id = tokenizer_repo or load_model_config(config_path).tokenizer
    params: dict[str, object] = {"max_tokens": max_tokens} if max_tokens > 0 else {}

    client = BenchmarkClient(base_url=base_url, token_counter=HFTokenizerCounter(repo_id))
    try:
        result = await client.run_many([prompt] * iterations, warmup_count=warmup, **params)
    except InferenceOptimizerError as exc:
        logger.error("benchmark_failed", error=str(exc))
        typer.echo(f"Benchmark failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        await client.aclose()

    settings = get_settings()
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    from datetime import UTC, datetime

    out_path = settings.results_dir / f"benchmark_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out_path.write_text(result.model_dump_json(indent=2))

    typer.echo(json.dumps(result.summary.model_dump(), indent=2))
    typer.echo(f"Raw observations + summary written to {out_path}")


@app.command("workload-generate")
def workload_generate(
    path: Path = typer.Option(_DEFAULT_WORKLOAD_PATH, help="Output JSONL dataset path."),  # noqa: B008
    tokenizer_repo: str | None = typer.Option(
        None, help="HF repo id for tokenizer-aware lengths (defaults to model config's tokenizer)."
    ),
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        _DEFAULT_MODEL_CONFIG, help="Model config YAML path (tokenizer + context_limit source)."
    ),
    dataset_version: str = typer.Option("v1", help="Version label recorded in the manifest."),
    seed: int = typer.Option(0, help="Recorded in the manifest as the default sampling seed."),
) -> None:
    """Generate the versioned prompt dataset (JSONL) plus its provenance manifest."""
    from inference_optimizer.benchmark import HFTokenizerCounter
    from inference_optimizer.workload import (
        build_manifest,
        generate_dataset,
        save_dataset,
        save_manifest,
        validate_dataset,
    )
    from inference_optimizer.workload.generator import (
        DEFAULT_SAFETY_MARGIN,
        DEFAULT_TIERS,
        GENERATOR_SOURCE_PATH,
    )

    model_config = load_model_config(config)
    repo_id = tokenizer_repo or model_config.tokenizer
    tokenizer = HFTokenizerCounter(repo_id)
    context_limit = model_config.context_limit

    records = generate_dataset(tokenizer, context_limit=context_limit)
    errors, warnings = validate_dataset(records, context_limit=context_limit)
    for warning in warnings:
        typer.echo(f"warning: {warning}", err=True)
    if errors:
        for error in errors:
            typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1)

    save_dataset(path, records)
    manifest = build_manifest(
        dataset_version=dataset_version,
        dataset_path=path,
        tokenizer_repo_id=repo_id,
        tokenizer_method=tokenizer.method,
        seed=seed,
        record_count=len(records),
        generation_settings={
            "tiers": DEFAULT_TIERS,
            "context_limit": context_limit,
            "safety_margin": DEFAULT_SAFETY_MARGIN,
            "categories": sorted({record.category for record in records}),
            "variants_per_tier": 2,
        },
        generator_source_path=GENERATOR_SOURCE_PATH,
    )
    manifest_path = path.with_suffix(".manifest.json")
    save_manifest(manifest_path, manifest)

    typer.echo(f"Wrote {len(records)} records to {path}")
    typer.echo(f"Wrote manifest to {manifest_path}")


@app.command("workload-validate")
def workload_validate(
    path: Path = typer.Option(_DEFAULT_WORKLOAD_PATH, help="JSONL dataset path to validate."),  # noqa: B008
) -> None:
    """Validate a prompt dataset (built-in or user-provided)."""
    from inference_optimizer.workload import load_dataset, validate_dataset

    try:
        records = load_dataset(path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load dataset: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    errors, warnings = validate_dataset(records)
    for warning in warnings:
        typer.echo(f"warning: {warning}")
    for error in errors:
        typer.echo(f"error: {error}", err=True)

    if errors:
        typer.echo(
            f"{len(errors)} error(s), {len(warnings)} warning(s) across {len(records)} records."
        )
        raise typer.Exit(code=1)
    typer.echo(f"OK: {len(records)} records valid, {len(warnings)} warning(s).")


@app.command("workload-sample")
def workload_sample(
    path: Path = typer.Option(  # noqa: B008
        _DEFAULT_WORKLOAD_PATH, help="JSONL dataset path (built-in or user-provided)."
    ),
    count: int = typer.Option(..., help="Number of records to sample."),
    seed: int = typer.Option(  # noqa: B008
        ..., help="Random seed; same seed + inputs always yields the same sample."
    ),
    category: list[str] = typer.Option(  # noqa: B008
        [], help="Restrict to these categories (repeatable)."
    ),
    input_length: list[int] = typer.Option(  # noqa: B008
        [], help="Restrict to these input-length tiers (repeatable)."
    ),
) -> None:
    """Reproducibly sample records from a dataset and print them as JSONL."""
    from inference_optimizer.workload import load_dataset, sample_records

    try:
        records = load_dataset(path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load dataset: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    sampled = sample_records(
        records,
        count=count,
        seed=seed,
        categories=category or None,  # type: ignore[arg-type]
        input_length_targets=input_length or None,  # type: ignore[arg-type]
    )
    for record in sampled:
        typer.echo(record.model_dump_json())


@app.command("baseline")
def baseline(
    config: Path = typer.Option(Path("configs/baseline.yaml"), help="Baseline config YAML."),  # noqa: B008
) -> None:
    """Run the Day 6 baseline benchmark end-to-end (readiness check, warmup,
    fixed workload at concurrency=1, repeated), writing raw JSONL + aggregate
    JSON/CSV to the config's output_dir. See docs/baseline.md.
    """
    asyncio.run(_run_baseline_command(config))


async def _run_baseline_command(config_path: Path) -> None:
    from inference_optimizer.baseline import load_baseline_config, run_baseline

    try:
        baseline_config = load_baseline_config(config_path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load baseline config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    report = await run_baseline(baseline_config)

    if report.status == "unavailable":
        typer.echo(f"Baseline run unavailable: {report.unavailable_reason}", err=True)
        raise typer.Exit(code=1)

    typer.echo(
        f"Baseline run {report.run_metadata.run_id} completed "
        f"({len(report.repeats)} repeat(s)); results in {baseline_config.output_dir}"
    )
    for repeat in report.repeats:
        summary = repeat.summary
        typer.echo(
            f"repeat {repeat.repeat_index}: latency p50={summary.latency_ms.p50}ms "
            f"p95={summary.latency_ms.p95}ms p99={summary.latency_ms.p99}ms "
            f"ttft p50={summary.ttft_ms.p50}ms tpot p50={summary.tpot_ms.p50}ms "
            f"throughput p50={summary.throughput_tokens_per_second.p50}tok/s "
            f"req/s={repeat.requests_per_second} failure_rate={summary.failure_rate}"
        )


@app.command("report")
def report(
    baseline_report: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        ..., help="Path to a baseline_*_report.json file (from `baseline`)."
    ),
    observations: Path | None = typer.Option(  # noqa: B008
        None,
        help=(
            "Path to the matching baseline_*_observations.jsonl file "
            "(required unless the report's status is 'unavailable')."
        ),
    ),
    output_dir: Path = typer.Option(  # noqa: B008
        Path("reports/baseline"), help="Where to write report.md/report.html/plots."
    ),
) -> None:
    """Parse a Day 6 baseline run's artifacts and generate a validated Markdown +
    HTML report with distribution plots, repeat variability, and flags. See
    docs/reporting.md.
    """
    from inference_optimizer.report import generate_report

    try:
        report_data = generate_report(baseline_report, observations, output_dir)
    except InferenceOptimizerError as exc:
        logger.error("report_generation_failed", error=str(exc))
        typer.echo(f"Report generation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Report written to {output_dir / 'report.md'} and {output_dir / 'report.html'}")
    for flag in report_data.flags:
        typer.echo(f"[{flag.level.upper()}] {flag.code}: {flag.message}")


@app.command("quantization-benchmark")
def quantization_benchmark(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/quantization_matrix.yaml"), help="Quantization matrix config YAML."
    ),
    reports_dir: Path = typer.Option(  # noqa: B008
        Path("reports/quantization"), help="Where to write the comparison table/plots/findings."
    ),
) -> None:
    """Run the Day 9 quantization benchmark matrix: one baseline run per
    configured precision/backend experiment, sharing identical prompts,
    sampling settings, and target output lengths. Writes a comparison CSV,
    bar-chart plots, and a Markdown findings document to `reports_dir`. See
    docs/quantization.md.
    """
    asyncio.run(_run_quantization_benchmark_command(config, reports_dir))


async def _run_quantization_benchmark_command(config_path: Path, reports_dir: Path) -> None:
    from inference_optimizer.quantization import (
        load_quantization_matrix,
        run_quantization_matrix,
        write_comparison_csv,
        write_findings_markdown,
    )

    try:
        matrix_config = load_quantization_matrix(config_path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load quantization matrix config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    report = await run_quantization_matrix(matrix_config)

    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_comparison_csv(report.comparison_rows, reports_dir / "comparison.csv")
    findings_path = write_findings_markdown(report, reports_dir / "findings.md")

    try:
        from inference_optimizer.quantization.plots import generate_comparison_plots

        plot_paths = generate_comparison_plots(report.comparison_rows, reports_dir)
    except ImportError:
        logger.info("quantization_plots_skipped_matplotlib_not_installed")
        plot_paths = {}

    for result in report.results:
        status_detail = (
            "completed"
            if result.status == "completed"
            else f"{result.status}: {result.unavailable_reason}"
        )
        typer.echo(f"{result.spec.id} ({result.spec.precision_label}): {status_detail}")

    if report.confounded_by_backend:
        typer.echo(
            "WARNING: comparison spans multiple backend_type values -- "
            "see findings.md's confounding disclosure.",
            err=True,
        )

    typer.echo(f"Comparison table: {csv_path}")
    typer.echo(f"Findings document: {findings_path}")
    for field_name, path in plot_paths.items():
        typer.echo(f"Plot ({field_name}): {path}")


@app.command("load-test")
def load_test(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/load_test.yaml"), help="Load test config YAML."
    ),
    base_url: str | None = typer.Option(
        None, help="Override the config's base_url (e.g. a running `serve` instance)."
    ),
    reports_dir: Path = typer.Option(  # noqa: B008
        Path("reports/load_test"), help="Where to write tables/plots/findings."
    ),
) -> None:
    """Run the Day 10 concurrent load-testing engine: closed-loop concurrency
    sweeps and open-loop arrival-rate sweeps against a running API server,
    with hardware-aware clamping, warmup/steady/cooldown phases, and a
    throughput-vs-p95-latency saturation finding. See docs/load_testing.md.
    """
    asyncio.run(_run_load_test_command(config, base_url, reports_dir))


async def _run_load_test_command(
    config_path: Path, base_url_override: str | None, reports_dir: Path
) -> None:
    from inference_optimizer.loadtest import (
        load_load_test_config,
        run_load_test,
        write_findings_markdown,
        write_outcomes_jsonl,
        write_report_json,
    )

    try:
        load_test_config = load_load_test_config(config_path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load load test config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if base_url_override:
        load_test_config = load_test_config.model_copy(update={"base_url": base_url_override})

    report = await run_load_test(load_test_config)

    load_test_config.output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_json_path = write_report_json(
        report, load_test_config.output_dir / "load_test_report.json"
    )
    outcomes_path = write_outcomes_jsonl(
        report, load_test_config.output_dir / "load_test_outcomes.jsonl"
    )
    findings_path = write_findings_markdown(report, reports_dir / "findings.md")

    plot_paths: dict[str, Path] = {}
    try:
        from inference_optimizer.loadtest.plots import (
            generate_closed_loop_plot,
            generate_open_loop_plot,
        )

        closed_plot = generate_closed_loop_plot(report.closed_loop_results, reports_dir)
        if closed_plot:
            plot_paths["throughput_vs_latency"] = closed_plot
        open_plot = generate_open_loop_plot(report.open_loop_results, reports_dir)
        if open_plot:
            plot_paths["arrival_rate_vs_latency"] = open_plot
    except ImportError:
        logger.info("loadtest_plots_skipped_matplotlib_not_installed")

    for note in report.hardware_skipped_concurrency_levels:
        typer.echo(f"SKIPPED (hardware limit): {note.reason}", err=True)
    for closed_result in report.closed_loop_results:
        typer.echo(
            f"closed_loop concurrency={closed_result.concurrency}: "
            f"throughput={closed_result.summary.achieved_throughput_requests_per_second:.2f}req/s "
            f"p95={closed_result.summary.latency_ms.p95}ms "
            f"failure_rate={closed_result.summary.failure_rate}"
        )
    for open_result in report.open_loop_results:
        typer.echo(
            f"open_loop target_rate={open_result.target_arrival_rate_per_second}req/s "
            f"achieved_rate={open_result.achieved_arrival_rate_per_second:.2f}req/s "
            f"p95={open_result.summary.latency_ms.p95}ms "
            f"failure_rate={open_result.summary.failure_rate}"
        )

    if report.saturation.observed:
        typer.echo(f"Saturation observed at concurrency {report.saturation.concurrency_level}.")
    else:
        typer.echo(f"Saturation not observed: {report.saturation.detail}")

    typer.echo(f"Raw outcomes: {outcomes_path}")
    typer.echo(f"Report JSON: {report_json_path}")
    typer.echo(f"Findings document: {findings_path}")
    for field_name, path in plot_paths.items():
        typer.echo(f"Plot ({field_name}): {path}")


@app.command("batching-benchmark")
def batching_benchmark(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/batching_matrix.yaml"), help="Batching matrix config YAML."
    ),
    reports_dir: Path = typer.Option(  # noqa: B008
        Path("reports/batching"), help="Where to write the comparison table/plot/findings."
    ),
) -> None:
    """Run the Day 11 batching benchmark matrix: for each configured
    backend-specific batching configuration, measure low-concurrency latency
    directly against the backend and saturated throughput via a real HTTP
    concurrency sweep against the Day 4 API, with validation against the
    server's own startup log and a best-config finding under a p95 latency
    constraint. See docs/batching.md.
    """
    asyncio.run(_run_batching_benchmark_command(config, reports_dir))


async def _run_batching_benchmark_command(config_path: Path, reports_dir: Path) -> None:
    from inference_optimizer.batching import (
        load_batching_matrix,
        run_batching_matrix,
        write_comparison_csv,
        write_findings_markdown,
        write_report_json,
    )

    try:
        matrix_config = load_batching_matrix(config_path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load batching matrix config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    report = await run_batching_matrix(matrix_config)

    matrix_config.output_dir.mkdir(parents=True, exist_ok=True)
    report_json_path = write_report_json(
        report, matrix_config.output_dir / "batching_matrix_report.json"
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_comparison_csv(report.comparison_rows, reports_dir / "comparison.csv")
    findings_path = write_findings_markdown(report, reports_dir / "findings.md")

    plot_path = None
    try:
        from inference_optimizer.batching.plots import generate_tradeoff_plot

        plot_path = generate_tradeoff_plot(report.comparison_rows, reports_dir)
    except ImportError:
        logger.info("batching_plot_skipped_matplotlib_not_installed")

    for result in report.results:
        status_detail = (
            "completed"
            if result.status == "completed"
            else f"{result.status}: {result.unavailable_reason}"
        )
        typer.echo(f"{result.spec.id} ({result.spec.backend_type}): {status_detail}")
        if result.saturation_unavailable_reason:
            typer.echo(
                f"  saturation phase unavailable: {result.saturation_unavailable_reason}",
                err=True,
            )

    if report.best_config is not None:
        best = report.best_config
        typer.echo(
            f"Best observed config: {best.experiment_id} at concurrency {best.concurrency} "
            f"({best.achieved_throughput_requests_per_second:.3f} req/s, "
            f"p95={best.latency_ms_p95} ms). Scope: see findings.md."
        )
    else:
        typer.echo(
            f"No config met the p95 latency constraint "
            f"({matrix_config.p95_latency_constraint_ms:.0f} ms) with zero failures."
        )

    typer.echo(f"Full report JSON: {report_json_path}")
    typer.echo(f"Comparison table: {csv_path}")
    typer.echo(f"Findings document: {findings_path}")
    if plot_path:
        typer.echo(f"Tradeoff plot: {plot_path}")


@app.command("context-benchmark")
def context_benchmark(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/context_length_matrix.yaml"), help="Context-length matrix config YAML."
    ),
    reports_dir: Path = typer.Option(  # noqa: B008
        Path("reports/context_length"), help="Where to write the comparison table/plots/findings."
    ),
) -> None:
    """Run the Day 12 context-length / KV-cache benchmark matrix: for each
    configured input-length target (and optional llama.cpp cache/prefix-reuse
    experiment), measure sequential TTFT/TPOT/latency, peak memory, and
    throughput/failure-rate at one fixed concurrency level. Writes a
    comparison CSV, scaling plots, and a Markdown findings document to
    `reports_dir`. See docs/context_length.md.
    """
    asyncio.run(_run_context_benchmark_command(config, reports_dir))


async def _run_context_benchmark_command(config_path: Path, reports_dir: Path) -> None:
    from inference_optimizer.context_length import (
        load_context_length_matrix,
        run_context_length_matrix,
        write_comparison_csv,
        write_findings_markdown,
        write_report_json,
    )

    try:
        matrix_config = load_context_length_matrix(config_path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load context length matrix config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    report = await run_context_length_matrix(matrix_config)

    matrix_config.output_dir.mkdir(parents=True, exist_ok=True)
    report_json_path = write_report_json(
        report, matrix_config.output_dir / "context_length_report.json"
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_comparison_csv(report.comparison_rows, reports_dir / "comparison.csv")
    findings_path = write_findings_markdown(report, reports_dir / "findings.md")

    plot_paths: dict[str, Path] = {}
    try:
        from inference_optimizer.context_length.plots import generate_all_plots

        plot_paths = generate_all_plots(report.comparison_rows, reports_dir)
    except ImportError:
        logger.info("context_length_plots_skipped_matplotlib_not_installed")

    for result in report.results:
        status_detail = (
            "completed"
            if result.status == "completed"
            else f"{result.status}: {result.unavailable_reason}"
        )
        typer.echo(
            f"{result.spec.id} (input_length_target={result.spec.input_length_target}): "
            f"{status_detail}"
        )
        if result.throughput_unavailable_reason:
            typer.echo(
                f"  throughput phase unavailable: {result.throughput_unavailable_reason}",
                err=True,
            )

    for finding in report.cache_effect_findings:
        typer.echo(
            f"cache effect: {finding.experiment_id} vs {finding.baseline_experiment_id} "
            f"speedup={finding.speedup_ratio}"
        )

    typer.echo(f"Full report JSON: {report_json_path}")
    typer.echo(f"Comparison table: {csv_path}")
    typer.echo(f"Findings document: {findings_path}")
    for field_name, path in plot_paths.items():
        typer.echo(f"Plot ({field_name}): {path}")


@app.command("diagnose")
def diagnose(
    results_dir: Path = typer.Option(  # noqa: B008
        Path("results"), help="Root results directory to scan for completed run artifacts."
    ),
    output: Path = typer.Option(  # noqa: B008
        Path("reports/diagnostics/diagnostic_report.json"),
        help="Where to write the structured JSON diagnostic report.",
    ),
    pretty: bool = typer.Option(
        True, "--pretty/--no-pretty", help="Pretty-print the console summary."
    ),
) -> None:
    """Run Day 13's rule-based bottleneck diagnostic engine over every
    completed baseline/load-test/batching/context-length/quantization run
    artifact found under results_dir, printing one line per category
    (memory capacity pressure, GPU compute saturation, CPU-bound processing,
    prefill-heavy/decode-heavy workload, excessive queueing, low batching
    efficiency, throughput saturation, network/client overhead) and writing
    the full structured report as JSON. A category with insufficient
    evidence is reported as inconclusive, never guessed."""
    from inference_optimizer.diagnostics import (
        discover_evidence,
        run_diagnostics,
        write_report_json,
    )

    evidence = discover_evidence(results_dir)
    report = run_diagnostics(results_dir, evidence)

    report_path = write_report_json(report, output)

    typer.echo(f"Evidence loaded: {report.evidence_run_count} run(s) from {results_dir}")
    for d in report.diagnoses:
        confidence = f"/{d.confidence}" if d.confidence else ""
        typer.echo(f"[{d.status}{confidence}] {d.category}: {d.summary}")
        if pretty and d.recommended_experiments:
            for experiment in d.recommended_experiments:
                typer.echo(f"    next: {experiment}")

    typer.echo(f"Full report JSON: {report_path}")


@app.command("optimize")
def optimize(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/optimizer_search.yaml"), help="Optimizer search space config YAML."
    ),
    output: Path = typer.Option(  # noqa: B008
        Path("reports/optimizer/optimizer_report.json"),
        help="Where to write the structured JSON optimizer report.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help=(
            "Show the experiment matrix and estimated measured-time workload "
            "without starting any backend or running any benchmark."
        ),
    ),
) -> None:
    """Run Day 14's rule-based inference configuration optimizer: grid-search
    a configurable space of quantization/batching/cache/context/concurrency
    choices, measure each candidate with real Day 10 closed-loop runs
    (repeated independently per candidate), rank candidates that satisfy the
    configured p95-latency/peak-memory/failure-rate constraints by successful
    output tokens/sec, compute a Pareto frontier over latency/throughput/
    memory, and recommend the best observed configuration -- or explain why
    none qualified. When `quality` is configured, Day 17 also runs Day 16's
    output-quality evaluation once per quantization choice, excludes any
    choice below its minimum quality score or regressed past the allowed
    degradation relative to the reference, and adds a quality-violation-count
    axis to the Pareto frontier. See docs/optimizer.md."""
    from inference_optimizer.optimizer import load_optimizer_config

    try:
        search_config = load_optimizer_config(config)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load optimizer search config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if dry_run:
        from inference_optimizer.optimizer.dry_run import build_dry_run_plan
        from inference_optimizer.optimizer.search_space import build_candidates

        try:
            candidates, rejections = build_candidates(search_config)
        except InferenceOptimizerError as exc:
            typer.echo(f"Search space error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

        plan = build_dry_run_plan(search_config, candidates, rejections)
        typer.echo("DRY RUN: no backend started, no benchmark executed.")
        typer.echo(
            f"{plan.candidate_count} candidate(s), {plan.rejected_count} rejected, "
            f"{plan.repeats} repeat(s) each."
        )
        for candidate in plan.candidates:
            typer.echo(
                f"  {candidate.candidate_id}: {candidate.description} "
                f"(~{candidate.estimated_measured_seconds:.1f}s measured, excludes "
                "backend startup time)"
            )
        for rejection in plan.rejections:
            typer.echo(f"  rejected {rejection.candidate_id}: {rejection.reason}")
        typer.echo(
            f"Estimated total measured time: "
            f"{plan.estimated_total_measured_seconds:.1f}s (excludes backend startup)."
        )
        return

    asyncio.run(_run_optimize_command(search_config, output))


async def _run_optimize_command(search_config: OptimizerSearchConfig, output: Path) -> None:
    from inference_optimizer.optimizer import (
        generate_quality_vs_throughput_plot,
        run_optimizer,
        write_report_json,
    )

    report = await run_optimizer(search_config)
    report_path = write_report_json(report, output)

    for rejection in report.rejections:
        typer.echo(f"rejected {rejection.candidate_id}: {rejection.reason}")

    for result in report.results:
        status_detail = (
            "completed"
            if result.status == "completed"
            else f"unavailable: {result.unavailable_reason}"
        )
        typer.echo(f"{result.spec.id}: {status_detail}")

    if report.quality_gate is None:
        typer.echo("Quality gate: not configured for this run.")
    else:
        typer.echo(f"Quality gate (dataset {report.quality_gate.dataset_version}):")
        for quantization_id, check in sorted(report.quality_gate.checks.items()):
            outcome = report.quality_gate.outcomes[quantization_id]
            if not check.satisfied:
                reasons = "; ".join(f"[{v.kind}] {v.detail}" for v in check.violations)
                typer.echo(f"  {quantization_id}: FAIL ({reasons})")
            else:
                typer.echo(
                    f"  {quantization_id}: PASS (cache_hit={outcome.cache_hit}, "
                    f"eval_report={outcome.eval_report_path})"
                )
        typer.echo(f"  {report.quality_gate.non_combinable_note}")

    typer.echo(f"Feasible candidates (satisfy constraints): {len(report.ranked_feasible)}")
    if report.recommendation is not None:
        rec = report.recommendation
        typer.echo(
            f"Recommended: {rec.candidate_id} "
            f"({rec.successful_output_tokens_per_second:.3f} successful tokens/s, "
            f"p95={rec.latency_ms_p95}, peak_memory_mb={rec.peak_memory_mb})"
        )
        typer.echo(f"  {rec.rationale}")
    else:
        typer.echo(f"No recommendation: {report.no_feasible_explanation}")

    typer.echo(f"Pareto frontier size: {len(report.pareto_frontier)}")
    typer.echo(report.search_scope_caveat)

    plot_path = generate_quality_vs_throughput_plot(
        report.results, report.quality_gate, output.parent
    )
    if plot_path is not None:
        typer.echo(f"Performance-vs-quality chart: {plot_path}")

    typer.echo(f"Full report JSON: {report_path}")


@app.command("simulate")
def simulate(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/simulator.yaml"), help="Workload simulator config YAML."
    ),
    output: Path = typer.Option(  # noqa: B008
        Path("reports/simulator/simulator_report.json"),
        help="Where to write the structured JSON comparison report.",
    ),
) -> None:
    """Run Day 15's realistic LLM serving workload simulator: build one
    reproducible traffic trace (category mixture, Poisson arrivals or
    closed-loop concurrency, optional bursts) and replay it verbatim against
    every configuration in configs_to_compare, measuring TTFT, p95/p99
    latency, throughput, errors, and peak memory under identical traffic.
    This is a synthetic trace, never real user/production traffic. See
    docs/simulator.md."""
    from inference_optimizer.simulator import load_simulator_config, validate_simulator_config

    try:
        sim_config = load_simulator_config(config)
        validate_simulator_config(sim_config)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load/validate simulator config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    asyncio.run(_run_simulate_command(sim_config, output))


async def _run_simulate_command(sim_config: SimulatorConfig, output: Path) -> None:
    from inference_optimizer.simulator import run_simulator, write_report_json

    report = await run_simulator(sim_config)
    report_path = write_report_json(report, output)

    typer.echo(
        f"Trace: seed={report.trace_seed} mode={report.trace_mode} "
        f"duration_mode={report.duration_mode} requests={report.trace_request_count}"
    )
    for row in report.comparison_rows:
        if row.status != "completed":
            typer.echo(f"{row.label}: unavailable")
            continue
        typer.echo(
            f"{row.label}: offered={row.offered_requests_per_second:.3f} req/s "
            f"successful={row.successful_requests_per_second:.3f} req/s "
            f"ttft_p50={row.ttft_ms_p50} latency_p95={row.latency_ms_p95} "
            f"latency_p99={row.latency_ms_p99} failure_rate={row.failure_rate} "
            f"peak_process_rss_mb={row.peak_process_rss_mb} "
            f"peak_gpu_memory_used_mb={row.peak_gpu_memory_used_mb}"
        )

    typer.echo(report.synthetic_data_caveat)
    typer.echo(report.real_vs_synthetic_caveat)
    typer.echo(f"Full report JSON: {report_path}")


@app.command("evaluate")
def evaluate(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/evaluation.yaml"), help="Evaluation config YAML."
    ),
) -> None:
    """Run Day 16's output-quality evaluation: for every model in the config,
    generate deterministic predictions over the versioned dataset, score them
    with task-appropriate metrics (exact match / structured validity / test
    pass rate / ROUGE-L), and, when reference_label/candidate_label are both
    set, compare the two runs for accuracy regressions. See docs/evaluation.md.
    """
    asyncio.run(_run_evaluate_command(config))


async def _run_evaluate_command(config_path: Path) -> None:
    from inference_optimizer.evaluation import (
        compare_runs,
        load_eval_config,
        load_eval_dataset,
        run_evaluation,
    )

    try:
        eval_config = load_eval_config(config_path)
        examples, manifest = load_eval_dataset(eval_config.dataset_path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load evaluation config/dataset: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    reports = {}
    for model_spec in eval_config.models:
        report = await run_evaluation(model_spec, eval_config, examples, manifest)
        reports[model_spec.label] = report
        if report.status == "unavailable":
            typer.echo(f"{model_spec.label}: unavailable ({report.unavailable_reason})", err=True)
            continue
        typer.echo(f"{model_spec.label}:")
        for summary in report.task_summaries:
            typer.echo(
                f"  {summary.task_type}: n_scored={summary.n_scored}/{summary.n_examples} "
                f"accuracy={summary.accuracy} mean_score={summary.mean_score} "
                f"ci={summary.confidence_interval}"
            )

    if eval_config.reference_label and eval_config.candidate_label:
        reference = reports.get(eval_config.reference_label)
        candidate = reports.get(eval_config.candidate_label)
        if reference is None or candidate is None:
            typer.echo(
                "Skipping regression comparison: reference_label/candidate_label "
                "not found among configured models.",
                err=True,
            )
        elif reference.status != "completed" or candidate.status != "completed":
            typer.echo(
                "Skipping regression comparison: reference or candidate run unavailable.",
                err=True,
            )
        else:
            regression = compare_runs(reference, candidate, eval_config.regression_threshold)
            regression_path = (
                eval_config.output_dir
                / f"regression_{regression.reference_label}_vs_{regression.candidate_label}.json"
            )
            regression_path.write_text(regression.model_dump_json(indent=2))
            typer.echo(f"Regression verdict: {regression.overall_verdict}")
            for finding in regression.findings:
                typer.echo(f"  {finding.task_type}: {finding.verdict} -- {finding.reasoning}")
            typer.echo(f"Full regression report JSON: {regression_path}")


@app.command("reliability-test")
def reliability_test(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/reliability.yaml"), help="Reliability test config YAML."
    ),
    reports_dir: Path = typer.Option(  # noqa: B008
        Path("reports/reliability"), help="Where to write the findings document."
    ),
) -> None:
    """Run the Day 18 reliability/fault-injection suite: backend-not-responding,
    request timeout, worker crash, excessive concurrency (reject and bounded-
    queue admission control), invalid input, context-limit, partial streaming,
    client cancellation, memory pressure, and restart/recovery -- all in-process
    against a FaultInjectingBackend (no subprocess, no real model, no exhausted
    host resources). See docs/reliability.md.
    """
    asyncio.run(_run_reliability_test_command(config, reports_dir))


async def _run_reliability_test_command(config_path: Path, reports_dir: Path) -> None:
    from inference_optimizer.reliability import (
        load_reliability_config,
        run_reliability_suite,
        write_findings_markdown,
        write_outcomes_jsonl,
        write_report_json,
    )

    try:
        reliability_config = load_reliability_config(config_path)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load reliability config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    report = await run_reliability_suite(reliability_config)

    reliability_config.output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_json_path = write_report_json(
        report, reliability_config.output_dir / "reliability_report.json"
    )
    outcomes_path = write_outcomes_jsonl(
        report, reliability_config.output_dir / "reliability_outcomes.jsonl"
    )
    findings_path = write_findings_markdown(report, reports_dir / "findings.md")

    for scenario in report.scenarios:
        typer.echo(
            f"{scenario.scenario}: {scenario.successful_requests}/{scenario.total_requests} "
            f"succeeded, failure_rate={scenario.failure_rate:.0%}, "
            f"rejection_rate={scenario.rejection_rate:.0%}, "
            f"p95_latency_ms={scenario.latency_ms.p95}"
        )
    typer.echo(f"Overall rejection rate: {report.overall_rejection_rate:.1%}")
    typer.echo(f"Raw outcomes: {outcomes_path}")
    typer.echo(f"Report JSON: {report_json_path}")
    typer.echo(f"Findings document: {findings_path}")


@app.command("regression-check")
def regression_check(
    baseline_report: Path = typer.Option(  # noqa: B008
        ..., help="Path to the reference baseline_*_report.json file."
    ),
    candidate_report: Path = typer.Option(  # noqa: B008
        ..., help="Path to the candidate (new) baseline_*_report.json file."
    ),
    thresholds_config: Path = typer.Option(  # noqa: B008
        Path("configs/regression.yaml"), help="Regression thresholds config YAML."
    ),
    output_dir: Path = typer.Option(  # noqa: B008
        Path("reports/regression"), help="Where to write regression_report.md/.json."
    ),
) -> None:
    """Day 20: compare a candidate baseline run against a reference baseline run
    for compatibility and performance regressions. Exits nonzero (code 2) for a
    confirmed regression, and nonzero (code 3) if the two runs are incompatible
    to compare. See docs/regression.md.
    """
    from inference_optimizer.regression import load_regression_thresholds, run_regression_check

    try:
        thresholds = load_regression_thresholds(thresholds_config)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load regression thresholds config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        report = run_regression_check(baseline_report, candidate_report, thresholds, output_dir)
    except InferenceOptimizerError as exc:
        typer.echo(f"Regression check failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Status: {report.status}")
    if report.status == "incompatible":
        for mismatch in report.compatibility.mismatches:
            typer.echo(f"incompatible [{mismatch.dimension}]: {mismatch.detail}")
        typer.echo(f"Report: {output_dir / 'regression_report.md'}")
        raise typer.Exit(code=3)

    for comparison in report.comparisons:
        typer.echo(
            f"{comparison.metric}: baseline={comparison.baseline_value} "
            f"candidate={comparison.candidate_value} "
            f"change={comparison.percent_change}% "
            f"confirmed={comparison.regression_confirmed} "
            f"inconclusive={comparison.inconclusive}"
        )
    typer.echo(f"Report: {output_dir / 'regression_report.md'}")

    if report.status == "regression_confirmed":
        raise typer.Exit(code=2)


@app.command("dashboard")
def dashboard(
    port: int = typer.Option(8501, help="Port to bind the Streamlit dashboard to."),
) -> None:
    """Launch Day 22's Streamlit dashboard (reads result/report files under
    results/ and reports/; never runs a benchmark itself). Requires the
    `dashboard` extra (`pip install -e ".[dashboard]"`). See docs/dashboard.md."""
    import subprocess
    import sys

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)],
            check=True,
        )
    except FileNotFoundError as exc:
        typer.echo(
            "streamlit is not installed. Run: pip install -e \".[dashboard]\"", err=True
        )
        raise typer.Exit(code=1) from exc
    except subprocess.CalledProcessError as exc:
        raise typer.Exit(code=exc.returncode) from exc


@experiment_app.command("run")
def experiment_run(
    config: Path = typer.Option(  # noqa: B008 - typer's standard idiom
        Path("configs/full_experiment.yaml"), help="Experiment suite config YAML."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show readiness checks and the per-choice stage plan without starting any backend.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help=(
            "Reload a prior run's state.json (matched by the config's run_id) and skip any "
            "quantization choice already completed, instead of starting a fresh run."
        ),
    ),
) -> None:
    """Day 25: run the end-to-end automated benchmark experiment suite --
    readiness + config validation, per-quantization-choice baseline
    (warmup + workload + Day 8 profiling), an optional closed-loop
    concurrency sweep, optional Day 16 quality evaluation, then a
    recommendation and Markdown+JSON report. Every per-choice failure is
    caught and recorded without aborting the rest of the run; see
    docs/experiment_suite.md."""
    from inference_optimizer.experiment_suite.config import load_suite_config

    try:
        suite_config = load_suite_config(config)
    except InferenceOptimizerError as exc:
        typer.echo(f"Failed to load experiment suite config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if dry_run:
        from inference_optimizer.experiment_suite.dry_run import build_dry_run_plan

        plan = build_dry_run_plan(suite_config)
        typer.echo("DRY RUN: no backend started, no benchmark executed.")
        typer.echo(f"Readiness: {'OK' if plan.readiness.ok else 'FAILED'}")
        for issue in plan.readiness.issues:
            typer.echo(f"  [{issue.severity}] {issue.scope}: {issue.detail}")
        for choice_plan in plan.choice_plans:
            typer.echo(f"{choice_plan.choice_id}:")
            for stage in choice_plan.stages:
                typer.echo(f"  - {stage}")
        if plan.run_quality_eval and plan.eval_reference_choice_id is not None:
            typer.echo(f"Regression comparison reference: {plan.eval_reference_choice_id}")
        if not plan.readiness.ok:
            raise typer.Exit(code=1)
        return

    asyncio.run(_run_experiment_suite_command(suite_config, config, resume))


async def _run_experiment_suite_command(
    suite_config: object, config_path: Path, resume: bool
) -> None:
    from inference_optimizer.experiment_suite.runner import run_suite

    state = await run_suite(suite_config, config_path, resume=resume)  # type: ignore[arg-type]

    typer.echo(f"Run: {state.run_id}")
    if not state.readiness_ok:
        typer.echo("Readiness FAILED:", err=True)
        for issue in state.readiness_issues:
            typer.echo(f"  {issue}", err=True)
        raise typer.Exit(code=1)

    for result in state.choice_results:
        detail = f" ({result.error})" if result.error else ""
        typer.echo(f"{result.choice_id}: {result.status}{detail}")

    if state.recommendation is not None:
        typer.echo(f"Recommended: {state.recommendation.get('choice_id')}")
        typer.echo(f"  {state.recommendation.get('rationale')}")
    else:
        typer.echo("No recommendation -- see suite report for details.")

    typer.echo(f"Report: {state.report_path}")


@app.command("experiment-api")
def experiment_api(
    host: str = typer.Option("127.0.0.1", help="Host to bind the experiment API to."),
    port: int = typer.Option(8100, help="Port to bind the experiment API to."),
    max_concurrent_jobs: int = typer.Option(
        1, help="Bounded job concurrency (this machine's single GPU -> 1 by default)."
    ),
    max_queue_size: int = typer.Option(10, help="Bounded job queue size."),
) -> None:
    """Run Day 23's experiment management API (uvicorn), blocking until
    interrupted. Separate from `serve` (which serves inference requests);
    this manages benchmark experiments as subprocess jobs. See
    docs/experiment_api.md."""
    import uvicorn

    from inference_optimizer.experiment_api import create_experiment_api

    uvicorn.run(
        create_experiment_api(
            max_concurrent_jobs=max_concurrent_jobs, max_queue_size=max_queue_size
        ),
        host=host,
        port=port,
    )


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", help="Host to bind the API server to."),
    port: int = typer.Option(8000, help="Port to bind the API server to."),
) -> None:
    """Run the FastAPI inference service (uvicorn), blocking until interrupted."""
    import uvicorn

    from inference_optimizer.api import create_app

    uvicorn.run(create_app(), host=host, port=port)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
