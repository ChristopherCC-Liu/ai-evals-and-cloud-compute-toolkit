"""Multi-Judge Position-Debiased Blind Evaluation Harness & Spoiler/Policy-Leakage Gate.

# [MOAT REDACTED / 核心评测提示词与路由权重护城河已抽离]
# Domain-specific multi-round judge evaluation prompt templates, calibrated model-tier
# cost/quality routing weights, and live anti-spoiler auditor prompts are withheld.
# This showcase exposes only the domain-agnostic position-debiased permutation, swapped
# pairwise reconciliation, statistical aggregation, and fail-closed sealing harness.

Provides stdlib-only primitives for rigorous LLM / agent evaluation:
1. Deterministic per-item candidate anonymization (`Candidate_A..F`) with a sealed mapping
   table kept strictly separate from judge prompts.
2. Swapped `X/Y` pairwise order-bias mitigation that measures position-flip consistency
   and neutralizes inconsistent position-dependent votes into ties.
3. Multi-judge criterion score aggregation with Wilson 95% confidence intervals for
   inter-rater agreement and normal-approximation score confidence intervals.
4. Fail-closed Spoiler / Policy-Leakage Gate enforcing the strict
   `ok | hint | leak | wrong` audit contract plus nested payload sealing verification.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import re
import string
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

ALLOWED_VERDICTS: frozenset[str] = frozenset({"ok", "hint", "leak", "wrong"})
FORBIDDEN_AUDIT_RESPONSE_KEYS: frozenset[str] = frozenset(
    {"answer", "correct", "correct_answer", "reason", "reasoning", "solution", "explanation"}
)
DEFAULT_Z_95: float = 1.959963984540054


@dataclass(frozen=True)
class EvaluationItem:
    """Raw evaluation item before anonymization."""

    item_id: str
    prompt: str
    responses: Mapping[str, str]


@dataclass(frozen=True)
class AnonymizedItem:
    """Judge-facing payload containing zero real model identifiers."""

    item_id: str
    prompt: str
    candidates: Mapping[str, str]  # e.g. {"Candidate_A": "...", "Candidate_B": "..."}


@dataclass(frozen=True)
class SealedMappingTable:
    """Sealed mapping from anonymized candidate labels back to true model IDs.

    Keep this object out of judge prompts and serialize it only inside the evaluator's
    private audit directory until judging finishes.
    """

    experiment_seed: str
    item_label_to_model: Mapping[str, Mapping[str, str]]

    def unseal_label(self, item_id: str, candidate_label: str) -> str:
        if item_id not in self.item_label_to_model:
            raise KeyError(f"Unknown item_id in sealed mapping: {item_id!r}")
        label_map = self.item_label_to_model[item_id]
        if candidate_label not in label_map:
            raise KeyError(f"Unknown candidate label {candidate_label!r} for item {item_id!r}")
        return label_map[candidate_label]

    def seal_hash(self) -> str:
        """Deterministic SHA-256 commitment over the sealed label assignment."""
        canonical = json.dumps(
            {
                "experiment_seed": self.experiment_seed,
                "items": {
                    item_id: dict(sorted(lbl_map.items()))
                    for item_id, lbl_map in sorted(self.item_label_to_model.items())
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _candidate_labels(count: int) -> list[str]:
    if count < 2:
        raise ValueError(f"At least 2 candidates are required for blind evaluation (got {count}).")
    if count > len(string.ascii_uppercase):
        raise ValueError(f"At most {len(string.ascii_uppercase)} candidates per item are supported.")
    return [f"Candidate_{letter}" for letter in string.ascii_uppercase[:count]]


def _deterministic_item_rng(experiment_seed: str, item_id: str) -> random.Random:
    digest = hashlib.sha256(f"{experiment_seed}\x1f{item_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def anonymize_candidates(
    items: Sequence[EvaluationItem],
    *,
    experiment_seed: str,
) -> tuple[list[AnonymizedItem], SealedMappingTable]:
    """Deterministically randomize candidate labels (`Candidate_A..F`) per item.

    Re-running with the same `(experiment_seed, items)` yields identical assignments, while
    each `item_id` receives an independent permutation so judges cannot infer model order
    across items.
    """
    if not experiment_seed or not experiment_seed.strip():
        raise ValueError("experiment_seed must be a non-empty string.")
    seen_ids: set[str] = set()
    anonymized_items: list[AnonymizedItem] = []
    sealed_map: dict[str, dict[str, str]] = {}

    for item in items:
        if item.item_id in seen_ids:
            raise ValueError(f"Duplicate item_id detected: {item.item_id!r}")
        seen_ids.add(item.item_id)
        model_ids = sorted(item.responses.keys())
        labels = _candidate_labels(len(model_ids))

        rng = _deterministic_item_rng(experiment_seed, item.item_id)
        shuffled_models = list(model_ids)
        rng.shuffle(shuffled_models)

        cand_texts: dict[str, str] = {}
        label_to_model: dict[str, str] = {}
        for label, model_id in zip(labels, shuffled_models):
            cand_texts[label] = item.responses[model_id]
            label_to_model[label] = model_id

        anonymized_items.append(
            AnonymizedItem(
                item_id=item.item_id,
                prompt=item.prompt,
                candidates=cand_texts,
            )
        )
        sealed_map[item.item_id] = label_to_model

    return anonymized_items, SealedMappingTable(
        experiment_seed=experiment_seed,
        item_label_to_model=sealed_map,
    )


@dataclass(frozen=True)
class PairwisePresentation:
    """A single slot-ordered `(X, Y)` pairwise comparison sent to a judge."""

    item_id: str
    pair_key: str
    order: str  # "forward" | "reverse"
    slot_x_label: str
    slot_y_label: str
    slot_x_text: str
    slot_y_text: str


@dataclass(frozen=True)
class PairwiseVote:
    """Raw judge verdict on one `(X, Y)` presentation."""

    item_id: str
    judge_id: str
    slot_x_label: str
    slot_y_label: str
    winner_slot: str  # "X" | "Y" | "tie"

    def __post_init__(self) -> None:
        if self.winner_slot not in ("X", "Y", "tie"):
            raise ValueError(f"winner_slot must be 'X', 'Y', or 'tie' (got {self.winner_slot!r}).")
        if self.slot_x_label == self.slot_y_label:
            raise ValueError("slot_x_label and slot_y_label must differ.")


@dataclass(frozen=True)
class ReconciledPairDecision:
    """Order-debiased decision for one `(item_id, judge_id, candidate_pair)`."""

    item_id: str
    judge_id: str
    pair_labels: tuple[str, str]
    forward_winner_label: str
    reverse_winner_label: str
    consistent: bool
    resolved_winner_model: str  # true model_id, "tie", or "inconsistent_tie"


@dataclass(frozen=True)
class PairwiseSummary:
    """Aggregated position-debiased pairwise evaluation results."""

    total_paired_comparisons: int
    consistent_pairs: int
    position_flip_consistency_rate: float
    position_flip_consistency_ci_95: tuple[float, float]
    first_slot_preference_rate: float
    inter_judge_agreement_rate: float | None
    inter_judge_agreement_ci_95: tuple[float, float] | None
    model_win_rates: Mapping[str, float]
    model_records: Mapping[str, Mapping[str, int]]
    decisions: tuple[ReconciledPairDecision, ...]


def wilson_interval(successes: int, total: int, *, z: float = DEFAULT_Z_95) -> tuple[float, float]:
    """Compute the Wilson score confidence interval for a binomial proportion."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid binomial counts: successes={successes}, total={total}")
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half_width), 4), round(min(1.0, center + half_width), 4))


def build_swapped_pairs(item: AnonymizedItem) -> list[PairwisePresentation]:
    """Generate both forward `(X, Y)` and swapped `(Y, X)` presentations for every candidate pair."""
    labels = sorted(item.candidates.keys())
    presentations: list[PairwisePresentation] = []
    for left, right in itertools.combinations(labels, 2):
        pair_key = f"{left}__vs__{right}"
        presentations.append(
            PairwisePresentation(
                item_id=item.item_id,
                pair_key=pair_key,
                order="forward",
                slot_x_label=left,
                slot_y_label=right,
                slot_x_text=item.candidates[left],
                slot_y_text=item.candidates[right],
            )
        )
        presentations.append(
            PairwisePresentation(
                item_id=item.item_id,
                pair_key=pair_key,
                order="reverse",
                slot_x_label=right,
                slot_y_label=left,
                slot_x_text=item.candidates[right],
                slot_y_text=item.candidates[left],
            )
        )
    return presentations


def _logical_winner_label(vote: PairwiseVote) -> str:
    if vote.winner_slot == "X":
        return vote.slot_x_label
    if vote.winner_slot == "Y":
        return vote.slot_y_label
    return "tie"


def reconcile_swapped_pairwise(
    votes: Sequence[PairwiseVote],
    mapping: SealedMappingTable,
) -> PairwiseSummary:
    """Reconcile forward/reverse pairwise votes, neutralize order flips, and unseal win rates."""
    if not votes:
        raise ValueError("votes must not be empty.")

    # Track raw first-slot bias on decisive votes
    decisive_raw = [v for v in votes if v.winner_slot in ("X", "Y")]
    first_slot_wins = sum(1 for v in decisive_raw if v.winner_slot == "X")
    first_slot_rate = round(first_slot_wins / len(decisive_raw), 4) if decisive_raw else 0.5

    grouped: dict[tuple[str, str, tuple[str, str]], list[PairwiseVote]] = defaultdict(list)
    for vote in votes:
        pair_key = tuple(sorted((vote.slot_x_label, vote.slot_y_label)))
        grouped[(vote.item_id, vote.judge_id, pair_key)].append(vote)

    decisions: list[ReconciledPairDecision] = []
    records: dict[str, dict[str, int]] = defaultdict(
        lambda: {"wins": 0, "losses": 0, "ties": 0, "inconsistent_ties": 0}
    )

    for (item_id, judge_id, pair_labels), pair_votes in sorted(grouped.items()):
        left, right = pair_labels
        fwd = [v for v in pair_votes if v.slot_x_label == left and v.slot_y_label == right]
        rev = [v for v in pair_votes if v.slot_x_label == right and v.slot_y_label == left]
        if len(fwd) != 1 or len(rev) != 1:
            raise ValueError(
                f"Expected exactly 1 forward and 1 reverse vote for "
                f"(item={item_id!r}, judge={judge_id!r}, pair={pair_labels}); "
                f"got forward={len(fwd)}, reverse={len(rev)}."
            )
        fwd_winner = _logical_winner_label(fwd[0])
        rev_winner = _logical_winner_label(rev[0])
        consistent = fwd_winner == rev_winner

        model_left = mapping.unseal_label(item_id, left)
        model_right = mapping.unseal_label(item_id, right)

        if consistent:
            if fwd_winner == "tie":
                resolved = "tie"
                records[model_left]["ties"] += 1
                records[model_right]["ties"] += 1
            else:
                resolved = mapping.unseal_label(item_id, fwd_winner)
                loser = model_right if resolved == model_left else model_left
                records[resolved]["wins"] += 1
                records[loser]["losses"] += 1
        else:
            resolved = "inconsistent_tie"
            records[model_left]["inconsistent_ties"] += 1
            records[model_right]["inconsistent_ties"] += 1

        decisions.append(
            ReconciledPairDecision(
                item_id=item_id,
                judge_id=judge_id,
                pair_labels=pair_labels,
                forward_winner_label=fwd_winner,
                reverse_winner_label=rev_winner,
                consistent=consistent,
                resolved_winner_model=resolved,
            )
        )

    total_pairs = len(decisions)
    consistent_pairs = sum(1 for d in decisions if d.consistent)
    consistency_rate = round(consistent_pairs / total_pairs, 4) if total_pairs else 0.0
    consistency_ci = wilson_interval(consistent_pairs, total_pairs)

    # Inter-judge agreement across judges who evaluated the same (item_id, pair_labels)
    by_item_pair: dict[tuple[str, tuple[str, str]], list[str]] = defaultdict(list)
    for d in decisions:
        by_item_pair[(d.item_id, d.pair_labels)].append(d.resolved_winner_model)

    judge_pair_agreements = 0
    judge_pair_total = 0
    for outcomes in by_item_pair.values():
        if len(outcomes) < 2:
            continue
        for a, b in itertools.combinations(outcomes, 2):
            judge_pair_total += 1
            if a == b:
                judge_pair_agreements += 1

    if judge_pair_total > 0:
        inter_judge_rate: float | None = round(judge_pair_agreements / judge_pair_total, 4)
        inter_judge_ci: tuple[float, float] | None = wilson_interval(
            judge_pair_agreements, judge_pair_total
        )
    else:
        inter_judge_rate = None
        inter_judge_ci = None

    win_rates: dict[str, float] = {}
    for model_id, rec in sorted(records.items()):
        total_games = rec["wins"] + rec["losses"] + rec["ties"] + rec["inconsistent_ties"]
        half_ties = 0.5 * (rec["ties"] + rec["inconsistent_ties"])
        win_rates[model_id] = round((rec["wins"] + half_ties) / total_games, 4) if total_games else 0.0

    return PairwiseSummary(
        total_paired_comparisons=total_pairs,
        consistent_pairs=consistent_pairs,
        position_flip_consistency_rate=consistency_rate,
        position_flip_consistency_ci_95=consistency_ci,
        first_slot_preference_rate=first_slot_rate,
        inter_judge_agreement_rate=inter_judge_rate,
        inter_judge_agreement_ci_95=inter_judge_ci,
        model_win_rates=win_rates,
        model_records={k: dict(v) for k, v in sorted(records.items())},
        decisions=tuple(decisions),
    )


@dataclass(frozen=True)
class JudgeScore:
    """Numeric evaluation score assigned by one judge to one anonymized candidate."""

    item_id: str
    judge_id: str
    candidate_label: str
    score: float
    dimensions: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelScoreStats:
    """Unsealed score statistics for a single model across items and judges."""

    model_id: str
    n_judgments: int
    mean: float
    std: float
    mean_ci_95: tuple[float, float]
    min_score: float
    max_score: float


@dataclass(frozen=True)
class MultiJudgeSummary:
    """Aggregated multi-judge scores and inter-rater agreement CI."""

    leaderboard: tuple[ModelScoreStats, ...]
    agreement_tolerance: float
    pairwise_agreement_rate: float | None
    pairwise_agreement_ci_95: tuple[float, float] | None
    agreement_pairs_evaluated: int


def aggregate_multi_judge_scores(
    scores: Sequence[JudgeScore],
    mapping: SealedMappingTable,
    *,
    agreement_tolerance: float = 1.0,
) -> MultiJudgeSummary:
    """Unseal multi-judge scores and compute per-model means + agreement 95% CI."""
    if not scores:
        raise ValueError("scores must not be empty.")
    if agreement_tolerance < 0:
        raise ValueError("agreement_tolerance must be non-negative.")

    by_model: dict[str, list[float]] = defaultdict(list)
    by_item_candidate: dict[tuple[str, str], list[float]] = defaultdict(list)

    for entry in scores:
        model_id = mapping.unseal_label(entry.item_id, entry.candidate_label)
        val = float(entry.score)
        by_model[model_id].append(val)
        by_item_candidate[(entry.item_id, entry.candidate_label)].append(val)

    stats_list: list[ModelScoreStats] = []
    for model_id, vals in by_model.items():
        n = len(vals)
        mean = sum(vals) / n
        if n > 1:
            variance = sum((v - mean) ** 2 for v in vals) / (n - 1)
            std = math.sqrt(variance)
            se = std / math.sqrt(n)
            ci = (round(mean - DEFAULT_Z_95 * se, 4), round(mean + DEFAULT_Z_95 * se, 4))
        else:
            std = 0.0
            ci = (round(mean, 4), round(mean, 4))
        stats_list.append(
            ModelScoreStats(
                model_id=model_id,
                n_judgments=n,
                mean=round(mean, 4),
                std=round(std, 4),
                mean_ci_95=ci,
                min_score=round(min(vals), 4),
                max_score=round(max(vals), 4),
            )
        )

    stats_list.sort(key=lambda s: (-s.mean, s.model_id))

    agree_hits = 0
    agree_total = 0
    for vals in by_item_candidate.values():
        if len(vals) < 2:
            continue
        for a, b in itertools.combinations(vals, 2):
            agree_total += 1
            if abs(a - b) <= agreement_tolerance:
                agree_hits += 1

    if agree_total > 0:
        rate: float | None = round(agree_hits / agree_total, 4)
        ci_95: tuple[float, float] | None = wilson_interval(agree_hits, agree_total)
    else:
        rate = None
        ci_95 = None

    return MultiJudgeSummary(
        leaderboard=tuple(stats_list),
        agreement_tolerance=agreement_tolerance,
        pairwise_agreement_rate=rate,
        pairwise_agreement_ci_95=ci_95,
        agreement_pairs_evaluated=agree_total,
    )


@dataclass(frozen=True)
class AuditItemResult:
    """Single audited item verdict from the independent Spoiler / Policy-Leakage Gate."""

    n: int
    verdict: str  # "ok" | "hint" | "leak" | "wrong"


@dataclass(frozen=True)
class GatedFilterResult:
    """Fail-closed gate output separating clean items from quarantined policy violations."""

    passed_indices: tuple[int, ...]
    passed_items: tuple[str, ...]
    blocked: Mapping[int, str]  # index -> verdict
    counts: Mapping[str, int]


class SpoilerPolicyGate:
    """Independent validator enforcing the strict `ok | hint | leak | wrong` sealing contract.

    In live deployments, an isolated auditor LLM receives the sealed answer key and returns ONLY
    label JSON (`{"items": [{"n": 0, "verdict": "ok|hint|leak|wrong"}]}`), never answer text
    or reasoning. This gate validates the contract fail-closed and blocks non-`ok` items.
    """

    def validate_audit_payload(
        self,
        payload: str | Mapping[str, Any],
        *,
        expected_indices: Sequence[int] | None = None,
    ) -> list[AuditItemResult]:
        data: Any = json.loads(payload) if isinstance(payload, str) else payload
        if not isinstance(data, Mapping) or "items" not in data:
            raise ValueError("Audit payload must be a JSON object with an 'items' list.")
        extra_top = set(data.keys()) - {"items"}
        if extra_top:
            raise ValueError(f"Audit payload contains disallowed top-level fields: {sorted(extra_top)}")
        raw_items = data["items"]
        if not isinstance(raw_items, list):
            raise ValueError("Audit payload 'items' field must be a list.")

        results: list[AuditItemResult] = []
        seen_indices: set[int] = set()
        for entry in raw_items:
            if not isinstance(entry, Mapping):
                raise ValueError(f"Each audit entry must be a mapping (got {type(entry).__name__}).")
            forbidden = set(entry.keys()) & FORBIDDEN_AUDIT_RESPONSE_KEYS
            if forbidden:
                raise ValueError(
                    f"Audit entry leaked disallowed explanation/answer fields: {sorted(forbidden)}"
                )
            extra = set(entry.keys()) - {"n", "verdict"}
            if extra:
                raise ValueError(f"Audit entry contains unexpected fields: {sorted(extra)}")
            idx = entry.get("n")
            verdict = entry.get("verdict")
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                raise ValueError(f"Audit entry 'n' must be a non-negative integer (got {idx!r}).")
            if idx in seen_indices:
                raise ValueError(f"Duplicate audit index n={idx}.")
            if not isinstance(verdict, str) or verdict not in ALLOWED_VERDICTS:
                raise ValueError(
                    f"Invalid verdict {verdict!r} for n={idx}; expected one of {sorted(ALLOWED_VERDICTS)}."
                )
            seen_indices.add(idx)
            results.append(AuditItemResult(n=idx, verdict=verdict))

        if expected_indices is not None:
            expected_set = set(expected_indices)
            if seen_indices != expected_set:
                missing = sorted(expected_set - seen_indices)
                unexpected = sorted(seen_indices - expected_set)
                raise ValueError(
                    f"Audit coverage mismatch (fail-closed): missing={missing}, unexpected={unexpected}"
                )

        return sorted(results, key=lambda r: r.n)

    def apply_gate(
        self,
        items: Sequence[str],
        auditor_fn: Callable[[Sequence[str]], str | Mapping[str, Any]],
    ) -> GatedFilterResult:
        """Run an isolated auditor callback and filter items strictly fail-closed."""
        raw_response = auditor_fn(items)
        expected = list(range(len(items)))
        validated = self.validate_audit_payload(raw_response, expected_indices=expected)

        passed_indices: list[int] = []
        passed_items: list[str] = []
        blocked: dict[int, str] = {}
        counts: dict[str, int] = {v: 0 for v in sorted(ALLOWED_VERDICTS)}

        for res in validated:
            counts[res.verdict] += 1
            if res.verdict == "ok":
                passed_indices.append(res.n)
                passed_items.append(items[res.n])
            else:
                blocked[res.n] = res.verdict

        return GatedFilterResult(
            passed_indices=tuple(passed_indices),
            passed_items=tuple(passed_items),
            blocked=blocked,
            counts=counts,
        )


class HeuristicSpoilerAuditor:
    """Offline deterministic auditor for demos and unit tests (zero external LLM calls)."""

    LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"\boption\s+[A-F]\s+is\s+correct\b", re.IGNORECASE),
        re.compile(r"\bcorrect\s+answer\s+is\b", re.IGNORECASE),
        re.compile(r"\bthe\s+answer\s+is\s+[A-F]\b", re.IGNORECASE),
    )
    HINT_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"\beliminate\s+option\s+[A-F]\b", re.IGNORECASE),
        re.compile(r"\brule\s+out\s+choice\s+[A-F]\b", re.IGNORECASE),
        re.compile(r"\bpick\s+the\s+(?:highest|lowest|only)\s+option\b", re.IGNORECASE),
    )

    def __init__(
        self,
        *,
        sealed_tokens: Sequence[str] = (),
        known_false_claims: Sequence[str] = (),
    ) -> None:
        self._sealed_tokens = tuple(t for t in sealed_tokens if t)
        self._false_claims = tuple(c.lower() for c in known_false_claims if c)

    def __call__(self, items: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        out: list[dict[str, Any]] = []
        for idx, text in enumerate(items):
            low = text.lower()
            if any(tok in text for tok in self._sealed_tokens) or any(
                pat.search(text) for pat in self.LEAK_PATTERNS
            ):
                verdict = "leak"
            elif any(claim in low for claim in self._false_claims):
                verdict = "wrong"
            elif any(pat.search(text) for pat in self.HINT_PATTERNS):
                verdict = "hint"
            else:
                verdict = "ok"
            out.append({"n": idx, "verdict": verdict})
        return {"items": out}


def _collect_nested_keys(obj: Any) -> set[str]:
    if isinstance(obj, Mapping):
        found = set(obj.keys())
        for val in obj.values():
            found.update(_collect_nested_keys(val))
        return found
    if isinstance(obj, (list, tuple)):
        found_list: set[str] = set()
        for elem in obj:
            found_list.update(_collect_nested_keys(elem))
        return found_list
    return set()


def assert_payload_sealed(
    payload: Any,
    *,
    forbidden_keys: Sequence[str] = (
        "correct_answer",
        "answer_key",
        "solution_html",
        "sealed_solution",
    ),
    secret_tokens: Sequence[str] = (),
    forbidden_patterns: Sequence[re.Pattern[str]] = (
        re.compile(r"\b[A-F]\s+is\s+correct\b", re.IGNORECASE),
    ),
) -> list[str]:
    """Return a list of sealing violations found in a pre-reveal API payload (empty = clean)."""
    violations: list[str] = []
    present_keys = _collect_nested_keys(payload)
    bad_keys = sorted(present_keys & set(forbidden_keys))
    if bad_keys:
        violations.append(f"forbidden keys present: {bad_keys}")

    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    for tok in secret_tokens:
        if tok and tok in serialized:
            violations.append(f"sealed token leaked: {tok!r}")
    for pat in forbidden_patterns:
        if pat.search(serialized):
            violations.append(f"forbidden answer-key pattern matched: {pat.pattern!r}")
    return violations
