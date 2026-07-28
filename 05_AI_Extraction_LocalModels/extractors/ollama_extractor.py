from __future__ import annotations

import argparse
import base64
import json
import re
import socket
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from jsonschema import Draft202012Validator


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTICLE_PREPS_DIR = REPO_ROOT / "data" / "article_preps"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "05_AI_Extraction_LocalModels" / "runs"
DEFAULT_SCHEMA_PATH = REPO_ROOT / "04_AI_Extraction_OpenAI_Models" / "schema_v2.json"
DEFAULT_PROMPT_PATH = REPO_ROOT / "04_AI_Extraction_OpenAI_Models" / "prompt_v2.txt"
DEFAULT_TEST_ARTICLES_CONFIG = (
    REPO_ROOT / "05_AI_Extraction_LocalModels" / "configs" / "test_articles.json"
)
ARTICLE_DIR_RE = re.compile(r"^a(?P<article_id>\d+)$", re.IGNORECASE)


@dataclass
class ArticleRunMetrics:
    article_id: int
    model: str
    mode: str
    processor_mode: str | None
    size_vram_bytes: int | None
    status: str
    wall_seconds: float
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_count: int | None
    prompt_eval_duration_ns: int | None
    eval_count: int | None
    eval_duration_ns: int | None
    prompt_tokens_per_second: float | None
    generation_tokens_per_second: float | None
    first_pass_json_valid: bool
    first_pass_schema_valid: bool
    validation_error_count: int
    error: str | None = None


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_article_id(article_dir: Path) -> int:
    match = ARTICLE_DIR_RE.match(article_dir.name)
    if match is None:
        raise ValueError(f"Expected article prep directory like a123, got: {article_dir.name}")
    return int(match.group("article_id"))


def parse_article_ids(raw_ids: list[str] | None) -> set[int] | None:
    if not raw_ids:
        return None

    article_ids: set[int] = set()
    for raw_id in raw_ids:
        for part in raw_id.split(","):
            part = part.strip().removeprefix("a")
            if part:
                article_ids.add(int(part))
    return article_ids


def load_article_ids_config(config_path: Path) -> set[int]:
    config = load_json(config_path)
    article_ids = config.get("article_ids")
    if not isinstance(article_ids, list):
        raise ValueError(f"Expected article_ids list in config: {config_path}")
    return {int(article_id) for article_id in article_ids}


def iter_article_dirs(article_preps_dir: Path, article_ids: set[int] | None) -> list[Path]:
    article_dirs = []
    for article_dir in sorted(article_preps_dir.glob("a*"), key=parse_article_id):
        if not article_dir.is_dir():
            continue
        article_id = parse_article_id(article_dir)
        if article_ids is None or article_id in article_ids:
            article_dirs.append(article_dir)
    return article_dirs


def extract_json_object(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Model response JSON was not an object.")
    return parsed


def page_images_for_article(article_dir: Path, max_images: int | None) -> list[str]:
    image_paths = sorted(article_dir.glob("page*.jpeg"))
    if max_images is not None:
        image_paths = image_paths[:max_images]
    images = []
    for image_path in image_paths:
        images.append(base64.b64encode(image_path.read_bytes()).decode("ascii"))
    return images


def build_prompt(prompt_text: str, article_text: str) -> str:
    return (
        f"{prompt_text.strip()}\n\n"
        "You are given extracted text from one scientific article below. "
        "Use page markers like '=== Page 1 ===' as page numbers for evidence. "
        "Return only the final JSON object. Do not wrap it in Markdown.\n\n"
        "ARTICLE TEXT:\n"
        f"{article_text.strip()}\n"
    )


def ollama_generate(
    *,
    host: str,
    model: str,
    prompt: str,
    schema: dict[str, Any],
    format_mode: str,
    images: list[str],
    temperature: float,
    num_ctx: int | None,
    num_predict: int | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    options: dict[str, Any] = {"temperature": temperature}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    if num_predict is not None:
        options["num_predict"] = num_predict

    response_format: str | dict[str, Any]
    if format_mode == "schema":
        response_format = schema
    else:
        response_format = "json"

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": response_format,
        "options": options,
    }
    if images:
        payload["images"] = images

    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, socket.timeout) as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc


def ollama_api_get(host: str, path: str, timeout_seconds: float = 10) -> dict[str, Any]:
    request = urllib.request.Request(f"{host.rstrip('/')}{path}", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return {}


def infer_processor_mode(*, size: Any, size_vram: Any) -> str:
    if not isinstance(size_vram, int) or size_vram <= 0:
        return "cpu"
    if isinstance(size, int) and size > 0:
        gpu_fraction = size_vram / size
        if gpu_fraction >= 0.99:
            return "gpu"
        return f"mixed_gpu_{gpu_fraction:.0%}"
    return "gpu"


def get_ollama_model_runtime(host: str, model: str) -> dict[str, Any]:
    ps = ollama_api_get(host, "/api/ps")
    models = ps.get("models")
    if not isinstance(models, list):
        return {"processor_mode": "unknown", "size_vram_bytes": None, "api_ps": ps}

    for loaded_model in models:
        if loaded_model.get("name") == model or loaded_model.get("model") == model:
            size_vram = loaded_model.get("size_vram")
            return {
                "processor_mode": infer_processor_mode(
                    size=loaded_model.get("size"),
                    size_vram=size_vram,
                ),
                "size_vram_bytes": size_vram if isinstance(size_vram, int) else None,
                "loaded_model": loaded_model,
                "api_ps": ps,
            }

    return {"processor_mode": "not_loaded", "size_vram_bytes": None, "api_ps": ps}


def rate(count: int | None, duration_ns: int | None) -> float | None:
    if not count or not duration_ns:
        return None
    seconds = duration_ns / 1_000_000_000
    if seconds <= 0:
        return None
    return count / seconds


def validate_result(result: dict[str, Any], validator: Draft202012Validator) -> list[str]:
    errors = sorted(validator.iter_errors(result), key=lambda error: list(error.path))
    messages = []
    for error in errors:
        path = "$"
        if error.path:
            path += "." + ".".join(str(part) for part in error.path)
        messages.append(f"{path}: {error.message}")
    return messages


def run_article(
    *,
    article_dir: Path,
    output_dir: Path,
    model: str,
    mode: str,
    host: str,
    prompt_text: str,
    schema: dict[str, Any],
    validator: Draft202012Validator,
    format_mode: str,
    temperature: float,
    num_ctx: int | None,
    num_predict: int | None,
    max_images: int | None,
    timeout_seconds: float,
) -> ArticleRunMetrics:
    article_id = parse_article_id(article_dir)
    article_output_dir = output_dir / f"a{article_id}"
    raw_response_path = article_output_dir / "ollama_response.json"
    raw_text_path = article_output_dir / "raw_output.txt"
    parsed_path = article_output_dir / "parsed.json"
    validation_path = article_output_dir / "validation_errors.json"

    t0 = perf_counter()
    try:
        article_text = load_text(article_dir / "text.txt")
        images = []
        if mode == "text-images":
            images = page_images_for_article(article_dir, max_images)

        response = ollama_generate(
            host=host,
            model=model,
            prompt=build_prompt(prompt_text, article_text),
            schema=schema,
            format_mode=format_mode,
            images=images,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            timeout_seconds=timeout_seconds,
        )
        wall_seconds = perf_counter() - t0
        runtime = get_ollama_model_runtime(host, model)
        save_json(raw_response_path, response)

        output_text = response.get("response", "")
        raw_text_path.parent.mkdir(parents=True, exist_ok=True)
        raw_text_path.write_text(output_text, encoding="utf-8")

        try:
            result = extract_json_object(output_text)
        except Exception as exc:
            (article_output_dir / "json_parse_error.txt").write_text(str(exc), encoding="utf-8")
            return ArticleRunMetrics(
                article_id=article_id,
                model=model,
                mode=mode,
                processor_mode=runtime.get("processor_mode"),
                size_vram_bytes=runtime.get("size_vram_bytes"),
                status="json_invalid",
                wall_seconds=wall_seconds,
                total_duration_ns=response.get("total_duration"),
                load_duration_ns=response.get("load_duration"),
                prompt_eval_count=response.get("prompt_eval_count"),
                prompt_eval_duration_ns=response.get("prompt_eval_duration"),
                eval_count=response.get("eval_count"),
                eval_duration_ns=response.get("eval_duration"),
                prompt_tokens_per_second=rate(
                    response.get("prompt_eval_count"), response.get("prompt_eval_duration")
                ),
                generation_tokens_per_second=rate(response.get("eval_count"), response.get("eval_duration")),
                first_pass_json_valid=False,
                first_pass_schema_valid=False,
                validation_error_count=0,
                error=str(exc),
            )

        save_json(parsed_path, result)

        validation_errors = validate_result(result, validator)
        save_json(validation_path, validation_errors)

        status = "schema_valid" if not validation_errors else "schema_invalid"
        return ArticleRunMetrics(
            article_id=article_id,
            model=model,
            mode=mode,
            processor_mode=runtime.get("processor_mode"),
            size_vram_bytes=runtime.get("size_vram_bytes"),
            status=status,
            wall_seconds=wall_seconds,
            total_duration_ns=response.get("total_duration"),
            load_duration_ns=response.get("load_duration"),
            prompt_eval_count=response.get("prompt_eval_count"),
            prompt_eval_duration_ns=response.get("prompt_eval_duration"),
            eval_count=response.get("eval_count"),
            eval_duration_ns=response.get("eval_duration"),
            prompt_tokens_per_second=rate(
                response.get("prompt_eval_count"), response.get("prompt_eval_duration")
            ),
            generation_tokens_per_second=rate(response.get("eval_count"), response.get("eval_duration")),
            first_pass_json_valid=True,
            first_pass_schema_valid=not validation_errors,
            validation_error_count=len(validation_errors),
        )
    except Exception as exc:
        wall_seconds = perf_counter() - t0
        article_output_dir.mkdir(parents=True, exist_ok=True)
        (article_output_dir / "error.txt").write_text(str(exc), encoding="utf-8")
        return ArticleRunMetrics(
            article_id=article_id,
            model=model,
            mode=mode,
            processor_mode=None,
            size_vram_bytes=None,
            status="failed",
            wall_seconds=wall_seconds,
            total_duration_ns=None,
            load_duration_ns=None,
            prompt_eval_count=None,
            prompt_eval_duration_ns=None,
            eval_count=None,
            eval_duration_ns=None,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
            first_pass_json_valid=False,
            first_pass_schema_valid=False,
            validation_error_count=0,
            error=str(exc),
        )


def run_id(model: str, mode: str) -> str:
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "-", model)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"ollama_{safe_model}_{mode}_{stamp}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local MD extraction with Ollama.")
    parser.add_argument("--model", default="gemma4:12b", help="Ollama model name.")
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama host URL.")
    parser.add_argument(
        "--mode",
        choices=["text", "text-images"],
        default="text",
        help="Use article text only, or article text plus rendered page images.",
    )
    parser.add_argument("--article-preps-dir", type=Path, default=DEFAULT_ARTICLE_PREPS_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--schema-path", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--prompt-path", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--article-ids", nargs="*", help="Article ids, e.g. 1 2 10 or 1,2,10.")
    parser.add_argument(
        "--test-articles",
        action="store_true",
        help="Use the shared accuracy-test article IDs.",
    )
    parser.add_argument(
        "--article-id-config",
        type=Path,
        default=DEFAULT_TEST_ARTICLES_CONFIG,
        help="JSON config containing an article_ids list; used with --test-articles.",
    )
    parser.add_argument("--limit", type=int, help="Optional maximum number of articles to process.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--format-mode",
        choices=["schema", "json"],
        default="schema",
        help="Use Ollama schema-constrained output or plain JSON mode.",
    )
    parser.add_argument("--num-ctx", type=int, default=131072)
    parser.add_argument("--num-predict", type=int, default=8192)
    parser.add_argument(
        "--max-images",
        type=int,
        help="Maximum rendered page images to send in text-images mode.",
    )
    parser.add_argument("--timeout-seconds", type=float, default=1800)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.test_articles and args.article_ids:
        parser.error("Use either --test-articles or --article-ids, not both.")

    article_ids = parse_article_ids(args.article_ids)
    if args.test_articles:
        article_ids = load_article_ids_config(args.article_id_config.resolve())

    article_dirs = iter_article_dirs(args.article_preps_dir.resolve(), article_ids)
    if args.limit is not None:
        article_dirs = article_dirs[: args.limit]
    if not article_dirs:
        parser.error("No matching article prep directories found.")

    schema = load_json(args.schema_path.resolve())
    prompt_text = load_text(args.prompt_path.resolve())
    validator = Draft202012Validator(schema)
    ollama_version = ollama_api_get(args.host, "/api/version")
    runtime_before = get_ollama_model_runtime(args.host, args.model)

    output_dir = args.output_root.resolve() / run_id(args.model, args.mode)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "model": args.model,
        "host": args.host,
        "mode": args.mode,
        "article_preps_dir": display_path(args.article_preps_dir.resolve()),
        "schema_path": display_path(args.schema_path.resolve()),
        "prompt_path": display_path(args.prompt_path.resolve()),
        "article_ids": [parse_article_id(article_dir) for article_dir in article_dirs],
        "temperature": args.temperature,
        "format_mode": args.format_mode,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "max_images": args.max_images,
        "timeout_seconds": args.timeout_seconds,
        "ollama_version": ollama_version.get("version"),
        "ollama_runtime_before": runtime_before,
    }
    save_json(output_dir / "run_config.json", run_config)

    metrics_path = output_dir / "metrics.jsonl"
    print(f"Writing run artifacts to {display_path(output_dir)}")
    print(f"Processing {len(article_dirs)} article(s) with {args.model} in {args.mode} mode.")

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        failures = 0
        for article_dir in article_dirs:
            metrics = run_article(
                article_dir=article_dir,
                output_dir=output_dir,
                model=args.model,
                mode=args.mode,
                host=args.host,
                prompt_text=prompt_text,
                schema=schema,
                validator=validator,
                format_mode=args.format_mode,
                temperature=args.temperature,
                num_ctx=args.num_ctx,
                num_predict=args.num_predict,
                max_images=args.max_images,
                timeout_seconds=args.timeout_seconds,
            )
            metrics_file.write(json.dumps(asdict(metrics), ensure_ascii=False) + "\n")
            metrics_file.flush()

            if metrics.status == "failed":
                failures += 1
                print(f"a{metrics.article_id}: FAILED after {metrics.wall_seconds:.2f}s: {metrics.error}")
            else:
                print(
                    f"a{metrics.article_id}: {metrics.status}, "
                    f"{metrics.processor_mode or 'unknown'}, "
                    f"{metrics.wall_seconds:.2f}s, "
                    f"prompt {metrics.prompt_tokens_per_second or 0:.1f} tok/s, "
                    f"gen {metrics.generation_tokens_per_second or 0:.1f} tok/s"
                )

    if failures:
        print(f"Completed with {failures} failure(s).")
        return 1

    print("Completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
