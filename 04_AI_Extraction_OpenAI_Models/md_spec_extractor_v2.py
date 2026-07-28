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
    try:
        return dict(obj)
    except Exception:
        return {}


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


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
        uploaded = client.files.create(file=f, purpose="user_data")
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
                    {"type": "input_text", "text": prompt_text},
                    {"type": "input_file", "file_id": file_id},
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
    return json.loads(output_text)


def extract_usage_metrics(response: Any) -> dict[str, Any]:
    usage = _to_dict(getattr(response, "usage", None))
    input_details = usage.get("input_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or {}

    return {
        "input_tokens": usage.get("input_tokens"),
        "cached_input_tokens": input_details.get("cached_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "reasoning_tokens": output_details.get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "response_id": getattr(response, "id", None),
        "status": getattr(response, "status", None),
        "model": getattr(response, "model", None),
    }


def extract_md_pdf(
    *,
    pdf_path: str | Path,
    schema_path: str | Path,
    prompt_path: str | Path,
    model: str = "gpt-5",
    with_web_search: bool = False,
    reasoning_effort: str | None = "medium",
    max_output_tokens: int | None = None,
    client: OpenAI | None = None,
) -> dict[str, Any]:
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

    t0 = perf_counter()
    response = client.responses.create(**request)
    wall_seconds = perf_counter() - t0

    result = parse_output_json(response)
    metrics = extract_usage_metrics(response)
    metrics["wall_seconds"] = wall_seconds

    return {
        "result": result,
        "metrics": metrics,
        "uploaded_file_id": file_id,
        "raw_response": _to_dict(response),
    }


def atoms_from_volume_nm3(volume_nm3: float) -> int:
    return round(101.0 * volume_nm3)


def atoms_from_rg_nm(rg_nm: float) -> int:
    return round(101.0 * (2.0 * (rg_nm + 0.4) + 2.0 * 1.5) ** 3)


def atoms_from_residues_globular(residues: int) -> int:
    rg_est = 0.224 * (residues ** 0.392)
    return round(101.0 * (2.0 * (rg_est + 0.4) + 2.0 * 1.5) ** 3)


def volume_from_box_sides_nm(sides_nm: list[float]) -> float | None:
    if not sides_nm:
        return None
    if len(sides_nm) == 1:
        return sides_nm[0] ** 3
    if len(sides_nm) >= 3:
        return sides_nm[0] * sides_nm[1] * sides_nm[2]
    return None


def atoms_from_chemical_formula_components(components: list[dict[str, Any]]) -> int | None:
    if not components:
        return None
    total = 0
    for comp in components:
        count = comp.get("count")
        atoms_per_molecule = comp.get("atoms_per_molecule")
        if count is None or atoms_per_molecule is None:
            return None
        total += int(count) * int(atoms_per_molecule)
    return int(total)


def empty_chosen_inputs() -> dict[str, Any]:
    return {
        "direct_atom_count": None,
        "box_volume_nm3": None,
        "rg_nm": None,
        "residues": None,
        "chemical_formula_components_used": [],
    }


def choose_atom_count_from_debug(debug: dict[str, Any]) -> tuple[int | None, str, dict[str, Any], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []

    direct_atom_count = debug.get("direct_atom_count")
    if direct_atom_count is not None:
        estimate = int(direct_atom_count)
        candidates.append({"method": "Direct", "estimate": estimate})
        return estimate, "Direct", {
            "direct_atom_count": estimate,
            "box_volume_nm3": None,
            "rg_nm": None,
            "residues": None,
            "chemical_formula_components_used": [],
        }, candidates

    chem_components = debug.get("chemical_formula_components", [])
    chem = atoms_from_chemical_formula_components(chem_components)
    if chem is not None:
        candidates.append({"method": "From Chemical Formula", "estimate": chem})
        return chem, "From Chemical Formula", {
            "direct_atom_count": None,
            "box_volume_nm3": None,
            "rg_nm": None,
            "residues": None,
            "chemical_formula_components_used": chem_components,
        }, candidates

    box_volume_nm3 = debug.get("box_volume_nm3")
    if box_volume_nm3 is None:
        box_volume_nm3 = volume_from_box_sides_nm(debug.get("box_side_lengths_nm", []))
    if box_volume_nm3 is not None:
        estimate = atoms_from_volume_nm3(float(box_volume_nm3))
        candidates.append({"method": "From Volume", "estimate": estimate})
        return estimate, "From Volume", {
            "direct_atom_count": None,
            "box_volume_nm3": float(box_volume_nm3),
            "rg_nm": None,
            "residues": None,
            "chemical_formula_components_used": [],
        }, candidates

    rg_candidates = debug.get("rg_candidates_nm", []) or []
    if rg_candidates:
        rg_nm = float(rg_candidates[0])
        estimate = atoms_from_rg_nm(rg_nm)
        candidates.append({"method": "Gyration Radius - From Volume", "estimate": estimate})
        return estimate, "Gyration Radius - From Volume", {
            "direct_atom_count": None,
            "box_volume_nm3": None,
            "rg_nm": rg_nm,
            "residues": None,
            "chemical_formula_components_used": [],
        }, candidates

    residues_text = debug.get("residue_count_from_text")
    if residues_text is not None:
        estimate = atoms_from_residues_globular(int(residues_text))
        candidates.append({"method": "Globular Model - From Volume", "estimate": estimate})
        return estimate, "Globular Model - From Volume", {
            "direct_atom_count": None,
            "box_volume_nm3": None,
            "rg_nm": None,
            "residues": int(residues_text),
            "chemical_formula_components_used": [],
        }, candidates

    residues_fig = debug.get("residue_count_from_figures")
    if residues_fig is not None:
        estimate = atoms_from_residues_globular(int(residues_fig))
        candidates.append({"method": "Globular Model - From Volume", "estimate": estimate})
        return estimate, "Globular Model - From Volume", {
            "direct_atom_count": None,
            "box_volume_nm3": None,
            "rg_nm": None,
            "residues": int(residues_fig),
            "chemical_formula_components_used": [],
        }, candidates

    residues_pdb = debug.get("residue_count_from_pdb")
    if residues_pdb is not None:
        estimate = atoms_from_residues_globular(int(residues_pdb))
        candidates.append({"method": "From PDB-Bank - Globular Model - From Volume", "estimate": estimate})
        return estimate, "From PDB-Bank - Globular Model - From Volume", {
            "direct_atom_count": None,
            "box_volume_nm3": None,
            "rg_nm": None,
            "residues": int(residues_pdb),
            "chemical_formula_components_used": [],
        }, candidates

    return None, "Unknown", empty_chosen_inputs(), candidates


def recompute_atom_counts_in_result(result: dict[str, Any]) -> dict[str, Any]:
    systems = result.get("systems", [])
    for system in systems:
        debug = system.get("atom_inference_debug") or {}

        atom_count, method, chosen_inputs, candidates = choose_atom_count_from_debug(debug)

        if atom_count is not None:
            system["atom_count"] = atom_count
            system["atoms_identification_method"] = method
            system["can_atoms_be_inferred"] = True

            if method == "Direct":
                system["atoms_reasoning_summary"] = f"Directly reported atom count: {atom_count}."
            elif method == "From Chemical Formula":
                system["atoms_reasoning_summary"] = "Atom count recomputed deterministically from extracted chemical composition."
            elif method == "From Volume":
                system["atoms_reasoning_summary"] = "Atom count recomputed deterministically from extracted or derived box volume using N_atoms = 101 * Volume_nm3."
            elif method == "Gyration Radius - From Volume":
                system["atoms_reasoning_summary"] = "Atom count recomputed deterministically from extracted gyration radius using the Rg-to-volume model."
            elif method == "Globular Model - From Volume":
                system["atoms_reasoning_summary"] = "Atom count recomputed deterministically from extracted residue count using the globular-model volume estimate."
            elif method == "From PDB-Bank - Globular Model - From Volume":
                system["atoms_reasoning_summary"] = "Atom count recomputed deterministically from residue count from PDB using the globular-model volume estimate."

            debug["chosen_method"] = method
            debug["chosen_inputs"] = chosen_inputs
            debug["candidate_atom_estimates"] = candidates
            debug["failure_reason"] = None
        else:
            system["atom_count"] = None
            system["atoms_identification_method"] = "Unknown"
            system["can_atoms_be_inferred"] = False
            debug["chosen_method"] = "Unknown"
            debug["chosen_inputs"] = empty_chosen_inputs()
            debug["candidate_atom_estimates"] = candidates
            debug["failure_reason"] = "No usable extracted inputs for deterministic atom estimation."

        system["atom_inference_debug"] = debug

    summary = result.get("summary_metrics")
    if isinstance(summary, dict):
        eligible_systems = [s for s in systems if s.get("is_relevant_atomistic_md")]

        atom_counts = [s.get("atom_count") for s in eligible_systems if s.get("atom_count") is not None]
        primary = next((s for s in eligible_systems if s.get("system_role") == "primary"), None)
        if primary is None and eligible_systems:
            primary = eligible_systems[0]

        summary["number_of_simulated_systems"] = len(eligible_systems)
        summary["typical_atoms_count"] = primary.get("atom_count") if primary else None
        summary["max_atoms_count"] = max(atom_counts) if atom_counts else None

        if primary:
            summary["atoms_identification_method"] = primary.get("atoms_identification_method")
            summary["atoms_reasoning_summary"] = primary.get("atoms_reasoning_summary")

        summary["can_atoms_be_inferred"] = any(
            s.get("can_atoms_be_inferred") for s in eligible_systems
        ) if eligible_systems else False

    return result
