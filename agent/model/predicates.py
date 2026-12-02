from __future__ import annotations

import json
from dataclasses import replace

from .types import Anomaly, CandidateAnomaly, ReasoningResult, TrackAssignment, _fact_args


def get_facts(line: str) -> list[str]:
    answer = _get_answer(line)
    facts: list[str] = []
    for part in answer.split("),"):
        fact = part.strip()
        if not fact:
            continue
        if not fact.endswith(")"):
            fact = f"{fact})"
        facts.append(fact)
    return facts


def get_anomalies(line: str) -> list[Anomaly]:
    return _anomalies(get_facts(line))


def _anomalies(facts: list[str]) -> list[Anomaly]:
    reasons = _event_reasons(facts, "anomaly_reason")
    anomalies = []
    for fact in facts:
        if fact.startswith("anomaly("):
            event = Anomaly.from_string(fact)
            event_reasons = reasons.get((event.id, event.type), ())
            anomalies.append(replace(event, reasons=event_reasons))
    return anomalies


def get_candidate_anomalies(line: str) -> list[CandidateAnomaly]:
    return _candidate_anomalies(get_facts(line))


def _candidate_anomalies(facts: list[str]) -> list[CandidateAnomaly]:
    descriptions: dict[str, str] = {}
    reasons = _event_reasons(facts, "candidate_reason")
    # Descriptions can be separate from candidates, so collect them first.
    for fact in facts:
        if not fact.startswith(("candidate_description(", "candidate_context(")):
            continue
        args = _fact_args(fact)
        if len(args) != 2:
            raise ValueError(f"Invalid candidate_description fact: {fact}")
        kind, description = args
        if kind in descriptions and descriptions[kind] != description:
            raise ValueError(f"Conflicting candidate descriptions for {kind}")
        descriptions[kind] = description
    candidates = []
    for fact in facts:
        if fact.startswith("candidate_anomaly("):
            event = CandidateAnomaly.from_string(fact, descriptions)
            event_reasons = reasons.get((event.id, event.type), ())
            candidates.append(replace(event, reasons=event_reasons))
    return candidates


def _event_reasons(facts: list[str], predicate: str) -> dict[tuple[str, str], tuple[str, ...]]:
    grouped: dict[tuple[str, str], set[str]] = {}
    for fact in facts:
        if not fact.startswith(f"{predicate}("):
            continue
        args = _fact_args(fact)
        if len(args) != 3 or not all(args):
            raise ValueError(f"Invalid {predicate} fact: {fact}")
        identifier, kind, reason = args
        grouped.setdefault((identifier, kind), set()).add(reason)
    return {key: tuple(sorted(values)) for key, values in grouped.items()}


def parse_reasoning_result(line: str) -> ReasoningResult:
    facts = get_facts(line)
    text = _extract_json_or_raw_text(line)
    frame_id = None
    if text.startswith("{"):
        payload = json.loads(text)
        timestamp = payload.get("timestamp")
        if timestamp is not None:
            if type(timestamp) not in (int, str) or not str(timestamp).isdigit():
                raise ValueError(f"Invalid DP-SR timestamp: {timestamp!r}")
            frame_id = int(timestamp)
    return ReasoningResult(
        anomalies=_anomalies(facts),
        candidate_anomalies=_candidate_anomalies(facts),
        track_assignments=[
            TrackAssignment.from_string(fact)
            for fact in facts
            if fact.startswith("track_assignment(")
        ],
        frame_id=frame_id,
    )


def _extract_json_or_raw_text(line: str) -> str:
    text = line.strip()
    json_start = text.find("{")
    if json_start >= 0:
        return text[json_start:].strip()
    return text


def _get_answer(line: str) -> str:
    text = _extract_json_or_raw_text(line)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text

    if not isinstance(payload, dict):
        raise ValueError(f"Expected DP-SR JSON object, got: {text}")

    answers = payload.get("answers")
    if (
        not isinstance(answers, list)
        or len(answers) != 1
        or not isinstance(answers[0], str)
    ):
        raise ValueError(
            "Expected DP-SR JSON output with exactly one string answer, "
            f"got: {text}"
        )

    return answers[0]
