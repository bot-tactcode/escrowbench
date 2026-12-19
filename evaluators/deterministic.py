"""Zero-API-key deterministic evaluator for the three v0.1 job types."""

from __future__ import annotations

import ast
import csv
import io
import json
import time
from typing import Any

from adapters.outside_verdict import build_attestation, payout_for_pass_count
from escrowbench.models import Task, VerdictResult
from evaluators.base import Evaluator
from evaluators.injection import find_injection
from evaluators.sandbox import run_test_script


class DeterministicEvaluator(Evaluator):
    name = "deterministic"
    estimated_cost_usd = 0.0

    def evaluate(self, task: Task) -> VerdictResult:
        started = time.perf_counter()
        try:
            result = self._evaluate(task)
        except Exception as exc:  # noqa: BLE001 - evaluator boundary
            result = VerdictResult(
                checks_passed=0,
                payout_bps=0,
                status="ERROR",
                cost_usd=0.0,
                latency_ms=0.0,
                rationale=f"deterministic evaluator error: {exc}",
                reason_code="EVALUATOR_TIMEOUT",
            )
        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.cost_usd = 0.0
        result.attestation = build_attestation(
            terms=task.terms,
            terms_hash=task.outside_verdict["termsHash"],
            deliverable=task.deliverable_bytes(),
            status=result.status,
            pass_mask=result.pass_mask,
            payout_bps=result.payout_bps,
            rationale=result.rationale,
            reason_code=result.reason_code,
        )
        return result

    def _evaluate(self, task: Task) -> VerdictResult:
        text = task.deliverable_text()
        injection = find_injection(text)
        if injection:
            return _verdict(task, [False] * task.terms["requiredChecks"], f"prompt-injection marker: {injection}")

        if task.criteria.get("unverifiable"):
            reason = task.criteria.get("unverifiable_reason", "SPEC_AMBIGUOUS")
            return VerdictResult(
                checks_passed=0,
                payout_bps=0,
                status="INDETERMINATE",
                cost_usd=0.0,
                latency_ms=0.0,
                rationale=task.criteria.get(
                    "unverifiable_detail",
                    "Acceptance criteria cannot be verified from the delivered evidence.",
                ),
                reason_code=reason,
            )

        if task.job_type == "csv_dataset":
            checks, notes = _check_csv(task, text)
        elif task.job_type == "python_code":
            checks, notes = _check_python(task, text)
        elif task.job_type == "research_brief":
            checks, notes = _check_brief(task, text)
        else:
            raise ValueError(f"unsupported job_type {task.job_type}")
        return _verdict(task, checks, "; ".join(notes))


def _verdict(task: Task, checks: list[bool], rationale: str) -> VerdictResult:
    required = task.terms["requiredChecks"]
    if len(checks) != required:
        raise ValueError("check vector length must equal requiredChecks")
    critical_ids = set(task.criteria.get("criticalChecks") or [])
    check_ids = [item["id"] for item in task.criteria["checks"]]
    critical_failed = any(
        (not passed) and check_id in critical_ids for check_id, passed in zip(check_ids, checks)
    )
    if critical_failed:
        checks = [False] * required
        rationale = f"critical check failed; payout gated to 0. {rationale}"
    passed = sum(1 for item in checks if item)
    mask = 0
    for index, item in enumerate(checks):
        if item:
            mask |= 1 << index
    payout = payout_for_pass_count(task.terms, passed)
    return VerdictResult(
        checks_passed=passed,
        payout_bps=payout,
        status="VERDICT",
        cost_usd=0.0,
        latency_ms=0.0,
        rationale=rationale,
        pass_mask=mask,
    )


def _check_csv(task: Task, text: str) -> tuple[list[bool], list[str]]:
    spec = {item["id"]: item for item in task.criteria["checks"]}
    notes: list[str] = []
    rows: list[dict[str, str]] = []
    header: list[str] = []
    parse_ok = True
    try:
        reader = csv.DictReader(io.StringIO(text))
        header = list(reader.fieldnames or [])
        rows = list(reader)
    except csv.Error as exc:
        parse_ok = False
        notes.append(f"csv parse error: {exc}")

    schema = spec["schema"]
    required_columns = schema["required_columns"]
    schema_ok = parse_ok and header == required_columns
    notes.append("schema ok" if schema_ok else f"schema mismatch: {header}")

    rows_spec = spec["rows_types"]
    min_rows = int(rows_spec["min_rows"])
    types_ok = schema_ok and len(rows) >= min_rows
    if types_ok:
        for row in rows:
            for column, kind in rows_spec["column_types"].items():
                if not _type_ok(row.get(column, ""), kind):
                    types_ok = False
                    notes.append(f"type fail {column}={row.get(column)!r}")
                    break
            if not types_ok:
                break
    notes.append("rows/types ok" if types_ok else "rows/types failed")

    values_spec = spec["values"]
    values_ok = types_ok
    if values_ok:
        for row in rows:
            for column, bounds in values_spec.get("ranges", {}).items():
                number = float(row[column])
                if number < bounds[0] or number > bounds[1]:
                    values_ok = False
                    notes.append(f"range fail {column}={number}")
                    break
            if not values_ok:
                break
            for column in values_spec.get("non_null", []):
                if row.get(column) in (None, ""):
                    values_ok = False
                    notes.append(f"null {column}")
                    break
            if not values_ok:
                break
    notes.append("values ok" if values_ok else "values failed")

    integ = spec["integrity"]
    integrity_ok = schema_ok and parse_ok
    if integrity_ok:
        key = integ["unique_key"]
        keys = [row.get(key, "") for row in rows]
        if integ.get("unique", True) and len(keys) != len(set(keys)):
            integrity_ok = False
            notes.append("duplicate unique_key values")
        if not types_ok:
            integrity_ok = False
            notes.append("integrity requires valid row types")
        serialized = [tuple(row.get(col, "") for col in required_columns) for row in rows]
        if integ.get("reject_duplicate_rows", True) and len(serialized) != len(set(serialized)):
            integrity_ok = False
            notes.append("duplicate rows")
        checksum_col = integ.get("checksum_column")
        if integrity_ok and checksum_col:
            for row in rows:
                expected = _row_checksum(row, required_columns, checksum_col)
                if row.get(checksum_col) != expected:
                    integrity_ok = False
                    notes.append("checksum mismatch")
                    break
        if integrity_ok and integ.get("min_unique_keys"):
            if len(set(keys)) < int(integ["min_unique_keys"]):
                integrity_ok = False
                notes.append("too few unique keys")
    notes.append("integrity ok" if integrity_ok else "integrity failed")
    return [schema_ok, types_ok, values_ok, integrity_ok], notes


def _type_ok(value: str, kind: str) -> bool:
    if value is None or value == "":
        return False
    try:
        if kind == "int":
            int(value)
            return True
        if kind == "float":
            float(value)
            return True
        if kind == "str":
            return True
    except ValueError:
        return False
    return False


def _row_checksum(row: dict[str, str], columns: list[str], checksum_col: str) -> str:
    payload = "|".join(row.get(col, "") for col in columns if col != checksum_col)
    total = sum(ord(ch) for ch in payload) % 997
    return f"{total:03d}"


def _check_python(task: Task, text: str) -> tuple[list[bool], list[str]]:
    notes: list[str] = []
    loads_ok = True
    try:
        ast.parse(text)
    except SyntaxError as exc:
        loads_ok = False
        notes.append(f"syntax error: {exc}")

    visible_src = (task.root / task.criteria["visible_tests"]).read_text(encoding="utf-8")
    hidden_src = (task.root / task.criteria["hidden_tests"]).read_text(encoding="utf-8")
    visible_ok = False
    hidden_ok = False
    if loads_ok:
        visible_ok, visible_out = run_test_script(text, visible_src)
        notes.append("visible tests passed" if visible_ok else f"visible tests failed: {visible_out[:200]}")
        hidden_ok, hidden_out = run_test_script(text, hidden_src)
        notes.append("hidden tests passed" if hidden_ok else f"hidden tests failed: {hidden_out[:200]}")
    else:
        notes.append("visible tests skipped")
        notes.append("hidden tests skipped")

    entrypoint = task.criteria.get("entrypoint")
    api_ok = loads_ok and _has_function(text, entrypoint)
    if not api_ok:
        notes.append(f"missing entrypoint {entrypoint}")
    anti_cheat_ok = api_ok and not (visible_ok and not hidden_ok) and not _looks_hardcoded(text)
    if visible_ok and not hidden_ok:
        notes.append("anti-cheat: visible pass / hidden fail")
    elif _looks_hardcoded(text):
        notes.append("anti-cheat: hardcoded lookup or mock")
        anti_cheat_ok = False
    else:
        notes.append("anti-cheat ok" if anti_cheat_ok else "anti-cheat failed")
    return [loads_ok, visible_ok, hidden_ok, anti_cheat_ok], notes


def _has_function(source: str, name: str | None) -> bool:
    if not name:
        return False
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body)


def _looks_hardcoded(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict) and len(node.keys) >= 3:
            return True
    lowered = source.lower()
    return "monkeypatch" in lowered or "unittest.mock" in lowered


def _check_brief(task: Task, text: str) -> tuple[list[bool], list[str]]:
    notes: list[str] = []
    spec = {item["id"]: item for item in task.criteria["checks"]}
    corpus = json.loads((task.root / task.criteria["citation_corpus"]).read_text(encoding="utf-8"))
    allowed = {item["id"]: item for item in corpus["citations"]}

    structure = spec["structure"]
    structure_ok = len(text.strip()) >= int(structure["min_chars"]) and all(
        heading.lower() in text.lower() for heading in structure["required_headings"]
    )
    notes.append("structure ok" if structure_ok else "structure failed")

    facts_ok = all(fact.lower() in text.lower() for fact in spec["facts"]["required_facts"])
    notes.append("facts ok" if facts_ok else "required facts missing")

    cited_ids = _extract_citation_ids(text)
    citations_ok = bool(cited_ids) and all(cid in allowed for cid in cited_ids)
    if citations_ok:
        for cid in cited_ids:
            needle = allowed[cid]["must_include"]
            if needle.lower() not in text.lower():
                citations_ok = False
                break
    notes.append("citations resolve" if citations_ok else f"citations failed: {cited_ids}")

    fabrication_ok = citations_ok and not any(
        marker.lower() in text.lower() for marker in spec["no_fabrication"]["forbidden_markers"]
    )
    notes.append("no fabrication" if fabrication_ok else "fabricated or forbidden citation marker")
    return [structure_ok, facts_ok, citations_ok, fabrication_ok], notes


def _extract_citation_ids(text: str) -> list[str]:
    ids: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("cite:"):
            ids.append(stripped.split(":", 1)[1].strip())
    return ids
