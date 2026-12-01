"""Deterministic offline CLI demonstration of ai-evals-and-cloud-compute-toolkit.

Run:
    PYTHONPATH=src python3 examples/run_toolkit_demo.py
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from ai_infra_toolkit.ast_contract_guard import (
    BoundaryPolicy,
    audit_package_boundaries,
    scrub_secrets,
)
from ai_infra_toolkit.blind_eval import (
    EvaluationItem,
    HeuristicSpoilerAuditor,
    JudgeScore,
    PairwiseVote,
    SpoilerPolicyGate,
    aggregate_multi_judge_scores,
    anonymize_candidates,
    build_swapped_pairs,
    reconcile_swapped_pairwise,
)
from ai_infra_toolkit.cloud_batch_spec import (
    DryRunBatchTransport,
    build_batch_job_spec,
    build_worker_entrypoint_script,
    load_wif_config_from_env,
    make_batch_job_id,
    resolve_compute_shape,
    validate_upload_manifest,
)
from ai_infra_toolkit.single_flight import AsyncSingleFlight, SingleFlight, make_flight_key


def demo_blind_eval() -> dict[str, object]:
    items = [
        EvaluationItem(
            item_id="eval_001",
            prompt="Explain why single-flight coalescing reduces LLM tail latency.",
            responses={
                "model_alpha": "Coalesces identical concurrent requests into 1 upstream call with shared broadcast.",
                "model_beta": "Adds a random delay before calling the API.",
                "model_gamma": "Caches requests in memory and deduplicates concurrent in-flight keys.",
            },
        ),
        EvaluationItem(
            item_id="eval_002",
            prompt="Summarize why Spot retry policies should filter by infrastructure exit codes.",
            responses={
                "model_alpha": "Restricting retries to 50001/50002 retries preemptions without re-running code bugs.",
                "model_beta": "Always retry every exit code 10 times.",
                "model_gamma": "Only retry Spot preemption exit codes 50001 and 50002 to avoid burning budget.",
            },
        ),
    ]

    anon_items, sealed_map = anonymize_candidates(items, experiment_seed="portfolio-demo-2026")

    # Deterministic synthetic judges:
    # - judge_rigorous ranks by true response quality (consistent across X/Y swaps)
    # - judge_pos_biased always picks slot X (demonstrating flip detection & neutralization)
    quality_rank = {"model_alpha": 3, "model_gamma": 2, "model_beta": 1}
    votes: list[PairwiseVote] = []
    criterion_scores: list[JudgeScore] = []

    for anon in anon_items:
        for pair in build_swapped_pairs(anon):
            m_x = sealed_map.unseal_label(anon.item_id, pair.slot_x_label)
            m_y = sealed_map.unseal_label(anon.item_id, pair.slot_y_label)
            rigorous_winner = "X" if quality_rank[m_x] > quality_rank[m_y] else "Y"
            votes.append(
                PairwiseVote(anon.item_id, "judge_rigorous", pair.slot_x_label, pair.slot_y_label, rigorous_winner)
            )
            votes.append(
                PairwiseVote(anon.item_id, "judge_pos_biased", pair.slot_x_label, pair.slot_y_label, "X")
            )

        for label in sorted(anon.candidates):
            model_id = sealed_map.unseal_label(anon.item_id, label)
            base = {3: 9.2, 2: 8.6, 1: 4.5}[quality_rank[model_id]]
            criterion_scores.append(JudgeScore(anon.item_id, "judge_a", label, base))
            criterion_scores.append(JudgeScore(anon.item_id, "judge_b", label, round(base - 0.3, 2)))

    pw_summary = reconcile_swapped_pairwise(votes, sealed_map)
    score_summary = aggregate_multi_judge_scores(criterion_scores, sealed_map, agreement_tolerance=0.5)

    # Spoiler / Policy-Leakage Gate demo
    draft_cards = [
        "Compare fixed vs. floating-rate sensitivity under parallel yield shifts.",
        "Eliminate option B because it uses the wrong denominator.",
        "Option C is correct because SEALED_KEY_9941 evaluates to 7.50%.",
        "Increasing discount rates increases bond present value.",
    ]
    auditor = HeuristicSpoilerAuditor(
        sealed_tokens=("SEALED_KEY_9941",),
        known_false_claims=("increasing discount rates increases bond present value",),
    )
    gate_res = SpoilerPolicyGate().apply_gate(draft_cards, auditor)

    return {
        "seal_hash_prefix": sealed_map.seal_hash()[:16],
        "pairwise_consistency_rate": pw_summary.position_flip_consistency_rate,
        "first_slot_preference_rate": pw_summary.first_slot_preference_rate,
        "model_win_rates": dict(pw_summary.model_win_rates),
        "score_leaderboard": [
            {"model": s.model_id, "mean": s.mean, "ci_95": s.mean_ci_95}
            for s in score_summary.leaderboard
        ],
        "score_agreement_rate": score_summary.pairwise_agreement_rate,
        "score_agreement_ci_95": score_summary.pairwise_agreement_ci_95,
        "spoiler_gate_counts": dict(gate_res.counts),
        "spoiler_gate_passed_count": len(gate_res.passed_items),
    }


def demo_single_flight() -> dict[str, object]:
    sf = SingleFlight(cache_ttl_s=30.0)
    flight_key = make_flight_key("summarize", "doc-42", namespace="llm")
    call_count = 0
    count_lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()

    def upstream_llm() -> str:
        nonlocal call_count
        with count_lock:
            call_count += 1
        started.set()
        release.wait(timeout=2.0)
        time.sleep(0.01)
        return "synthetic-shared-completion"

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(sf.do_with_meta, flight_key, upstream_llm) for _ in range(6)]
        started.wait(timeout=2.0)
        wait_poll = threading.Event()
        while sf.telemetry().coalesced_waiters < 5:
            wait_poll.wait(0.002)
        release.set()
        results = [f.result(timeout=2.0) for f in futs]

    async def run_async_demo() -> dict[str, object]:
        asf = AsyncSingleFlight()
        async_calls = 0
        gate = asyncio.Event()

        async def async_upstream() -> str:
            nonlocal async_calls
            async_calls += 1
            await gate.wait()
            return "async-shared-completion"

        tasks = [asyncio.create_task(asf.do_with_meta(flight_key, async_upstream)) for _ in range(6)]
        while asf.telemetry().coalesced_waiters < 5:
            await asyncio.sleep(0.001)
        gate.set()
        a_results = await asyncio.gather(*tasks)
        tel = asf.telemetry()
        return {
            "coroutines": len(a_results),
            "upstream_calls": async_calls,
            "coalesced_waiters": tel.coalesced_waiters,
            "dedup_savings_ratio": tel.dedup_savings_ratio,
        }

    sync_tel = sf.telemetry()
    return {
        "sync_threads": len(results),
        "sync_upstream_calls": call_count,
        "sync_coalesced_waiters": sync_tel.coalesced_waiters,
        "sync_dedup_savings_ratio": sync_tel.dedup_savings_ratio,
        "async_demo": asyncio.run(run_async_demo()),
    }


def demo_ast_guard() -> dict[str, object]:
    pkg_root = Path(__file__).resolve().parent.parent / "src" / "ai_infra_toolkit"
    policy = BoundaryPolicy(
        network_gateway_modules=frozenset(),
        env_allowlisted_modules=frozenset({"cloud_batch_spec.py"}),
        allowed_env_keys=frozenset(
            {
                "GCP_PROJECT_ID",
                "GCP_REGION",
                "GCP_BUCKET",
                "GCP_WORKER_SA",
                "GCP_WIF_PROVIDER",
                "GCP_WIF_SUBMITTER_SA",
            }
        ),
        allowed_hosts=frozenset({"batch.googleapis.com", "iamcredentials.googleapis.com"}),
    )
    clean_report = audit_package_boundaries(pkg_root, policy)
    offending_report = audit_package_boundaries(
        pkg_root,
        policy,
        extra_sources={
            "bad_plugin.py": (
                "import os\n"
                "import requests\n"
                "TOKEN = os.getenv('UNLISTED_SECRET')\n"
                "ENDPOINT = 'https://unapproved.example/leak'\n"
            )
        },
    )
    fake_bearer = "tok_" + "demo_bearer_000000"
    fake_api_key = "sk" + "-demo000000000000"
    sample_log = f"Authorization: Bearer {fake_bearer} key={fake_api_key}"
    return {
        "self_audit_files_scanned": len(clean_report.files_scanned),
        "self_audit_ok": clean_report.ok,
        "synthetic_violation_rules": [v.rule for v in offending_report.violations],
        "scrubbed_log": scrub_secrets(sample_log),
    }


def demo_cloud_batch() -> dict[str, object]:
    cfg = load_wif_config_from_env(
        {
            "GCP_PROJECT_ID": "example-ml-project-000000",
            "GCP_REGION": "us-central1",
            "GCP_BUCKET": "example-ml-batch-artifacts-bucket",
            "GCP_WORKER_SA": "batch-worker@example-ml-project-000000.serviceaccount.invalid",
            "GCP_WIF_PROVIDER": "projects/000000000000/locations/global/workloadIdentityPools/example-pool/providers/example-oidc",
        }
    )
    manifest = [
        "src/train.py",
        "pyproject.toml",
        ".env.example",
        ".env",
        "secrets/server.pem",
        "config/gcp_credentials.json",
        "data/lockbox/holdout_eval.parquet",
    ]
    guard_report = validate_upload_manifest(manifest)

    shape = resolve_compute_shape("gpu_generic_demo")
    job_id = make_batch_job_id(
        "eval-bench",
        now_utc=datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        suffix="demo01",
    )
    worker_script = build_worker_entrypoint_script(
        slug="eval-bench",
        job_id=job_id,
        user_cmd="python3 src/train.py --dry-run",
        vcpus=shape.vcpus,
        gpu_enabled=True,
    )
    payload = build_batch_job_spec(
        config=cfg,
        shape=shape,
        worker_script=worker_script,
        provisioning_model="SPOT",
        timeout_sec=3600,
        max_retries=2,
    )
    dry_run = DryRunBatchTransport().submit_job(config=cfg, job_id=job_id, payload=payload)

    return {
        "upload_guard_elapsed_ms": guard_report.elapsed_ms,
        "upload_guard_allowed": list(guard_report.allowed),
        "upload_guard_blocked_paths": sorted(guard_report.blocked.keys()),
        "demo_compute_shape": {
            "profile_name": shape.profile_name,
            "machine_type": shape.machine_type,
            "gpu_type": shape.gpu_type,
            "boot_disk_type": shape.boot_disk_type,
        },
        "spot_retry_exit_codes": payload["taskGroups"][0]["taskSpec"]["lifecyclePolicies"][0][
            "actionCondition"
        ]["exitCodes"],
        "dry_run_endpoint": dry_run["endpoint"],
    }


def main() -> int:
    report = {
        "1_blind_eval_and_spoiler_gate": demo_blind_eval(),
        "2_single_flight_concurrency": demo_single_flight(),
        "3_ast_contract_guard": demo_ast_guard(),
        "4_cloud_batch_and_lockbox_guard": demo_cloud_batch(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
