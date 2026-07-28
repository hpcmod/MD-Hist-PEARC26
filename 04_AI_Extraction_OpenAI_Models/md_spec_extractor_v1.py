from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

from openai import OpenAI


client = OpenAI()


def _to_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    try:
        return dict(obj)
    except Exception:
        return {}


def load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_text(path: str | Path) -> str:
    path = Path(path)
    return path.read_text(encoding="utf-8")


def save_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def upload_pdf(client: OpenAI, pdf_path: str | Path) -> str:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {pdf_path}")

    with pdf_path.open("rb") as f:
        uploaded = client.files.create(
            file=f,
            purpose="user_data",
        )
    return uploaded.id


def build_md_request(
    *,
    model: str,
    prompt_text: str,
    schema: dict[str, Any],
    file_id: str,
    with_web_search: bool = False,
    reasoning_effort: str | None = None,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": model,
        "store": False,
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": prompt_text,
                    },
                    {
                        "type": "input_file",
                        "file_id": file_id,
                    },
                ],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "md_simulation_characteristics",
                "strict": True,
                "schema": schema,
            }
        },
    }

    if with_web_search:
        request["tools"] = [{"type": "web_search"}]
        request["include"] = ["web_search_call.action.sources"]

    if reasoning_effort is not None:
        request["reasoning"] = {"effort": reasoning_effort}

    if max_output_tokens is not None:
        request["max_output_tokens"] = max_output_tokens

    return request


def parse_output_json(response: Any) -> dict[str, Any]:
    output_text = getattr(response, "output_text", None)
    if not output_text:
        raw = _to_dict(response)
        raise RuntimeError(
            "No response.output_text found. Raw response excerpt:\n"
            + json.dumps(raw, indent=2)[:4000]
        )

    try:
        return json.loads(output_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "response.output_text was not valid JSON.\n"
            f"First 4000 chars:\n{output_text[:4000]}"
        ) from exc


def extract_usage_metrics(response: Any) -> dict[str, Any]:
    usage = _to_dict(getattr(response, "usage", None))
    input_details = usage.get("input_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or {}

    created_at = getattr(response, "created_at", None)
    completed_at = getattr(response, "completed_at", None)

    return {
        "input_tokens": usage.get("input_tokens"),
        "cached_input_tokens": input_details.get("cached_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "reasoning_tokens": output_details.get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "created_at": created_at,
        "completed_at": completed_at,
        "server_elapsed_seconds": (
            (completed_at - created_at)
            if isinstance(created_at, (int, float)) and isinstance(completed_at, (int, float))
            else None
        ),
        "response_id": getattr(response, "id", None),
        "status": getattr(response, "status", None),
        "model": getattr(response, "model", None),
    }


def extract_md_pdf(
    *,
    pdf_path: str | Path,
    schema_path: str | Path,
    prompt_path: str | Path,
    model: str = "gpt-4o",
    with_web_search: bool = False,
    reasoning_effort: str | None = None,
    max_output_tokens: int | None = None,
    preflight_input_count: bool = False,
    include_raw_response: bool = False,
    client: OpenAI | None = None,
) -> dict[str, Any]:
    """
    Notebook-friendly helper.

    Returns a dict with:
      - result: parsed extraction JSON
      - metrics: timing + token usage
      - raw_response: optional full response dict
      - request: request payload summary
      - uploaded_file_id
    """
    if client is None:
        client = OpenAI()

    schema = load_json(schema_path)
    prompt_text = load_text(prompt_path)
    file_id = upload_pdf(client, pdf_path)

    request = build_md_request(
        model=model,
        prompt_text=prompt_text,
        schema=schema,
        file_id=file_id,
        with_web_search=with_web_search,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
    )

    preflight_input_tokens = None
    if preflight_input_count:
        count_response = client.responses.input_tokens.count(
            model=model,
            input=request["input"],
        )
        preflight_input_tokens = getattr(count_response, "input_tokens", None)

    t0 = perf_counter()
    response = client.responses.create(**request)
    wall_seconds = perf_counter() - t0

    result = parse_output_json(response)
    metrics = extract_usage_metrics(response)
    metrics["wall_seconds"] = wall_seconds
    metrics["preflight_input_tokens"] = preflight_input_tokens

    out = {
        "result": result,
        "metrics": metrics,
        "uploaded_file_id": file_id,
        "request_summary": {
            "model": model,
            "with_web_search": with_web_search,
            "reasoning_effort": reasoning_effort,
            "max_output_tokens": max_output_tokens,
            "response_format": "json_schema",
            "schema_name": "md_simulation_characteristics",
        },
    }

    if include_raw_response:
        out["raw_response"] = _to_dict(response)

    return out
