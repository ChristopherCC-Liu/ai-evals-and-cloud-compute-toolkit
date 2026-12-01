"""Comprehensive offline unit tests for ai-evals-and-cloud-compute-toolkit.

Run:
    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import io
import logging
import os
import tarfile
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

from ai_infra_toolkit.ast_contract_guard import (
    BoundaryPolicy,
    SecretScrubbingFilter,
    audit_package_boundaries,
    scan_source_boundaries,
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
    assert_payload_sealed,
    build_swapped_pairs,
    reconcile_swapped_pairwise,
    wilson_interval,
)
from ai_infra_toolkit.cloud_batch_spec import (
    SPOT_PREEMPTION_EXIT_CODES,
    ComputeShape,
    DemoHardwareTopologyProvider,
    DryRunBatchTransport,
    PathGuardViolation,
    assert_safe_upload_paths,
    build_batch_job_spec,
    build_safe_workspace_tarball,
    build_worker_entrypoint_script,
    check_upload_path,
    load_wif_config_from_env,
    make_batch_job_id,
    resolve_compute_shape,
    validate_upload_manifest,
)
from ai_infra_toolkit.single_flight import AsyncSingleFlight, SingleFlight, make_flight_key

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "src" / "ai_infra_toolkit"


class BlindEvalTests(unittest.TestCase):
    def _sample_items(self) -> list[EvaluationItem]:
        return [
            EvaluationItem(
                item_id=f"item_{i}",
                prompt=f"Synthetic prompt {i}",
                responses={
                    "model_alpha": f"Alpha response {i}",
                    "model_beta": f"Beta response {i}",
                    "model_gamma": f"Gamma response {i}",
                    "model_delta": f"Delta response {i}",
                },
            )
            for i in range(6)
        ]

    def test_deterministic_anonymization_and_sealed_mapping(self) -> None:
        items = self._sample_items()
        anon_1, map_1 = anonymize_candidates(items, experiment_seed="seed-2026")
        anon_2, map_2 = anonymize_candidates(items, experiment_seed="seed-2026")

        self.assertEqual(anon_1, anon_2)
        self.assertEqual(map_1.seal_hash(), map_2.seal_hash())

        for anon in anon_1:
            self.assertEqual(
                set(anon.candidates.keys()),
                {"Candidate_A", "Candidate_B", "Candidate_C", "Candidate_D"},
            )
            # Judge payload contains zero raw model IDs
            for label in anon.candidates:
                self.assertNotIn("model_", label)
                true_model = map_1.unseal_label(anon.item_id, label)
                self.assertIn(true_model, {"model_alpha", "model_beta", "model_gamma", "model_delta"})

        # Different items should not all share the exact same permutation
        perms = {
            tuple(map_1.unseal_label(a.item_id, lbl) for lbl in sorted(a.candidates))
            for a in anon_1
        }
        self.assertGreater(len(perms), 1)

    def test_swapped_pairwise_neutralizes_position_bias_and_computes_consistency(self) -> None:
        items = self._sample_items()[:2]
        anon_items, sealed = anonymize_candidates(items, experiment_seed="swap-test")
        rank = {"model_alpha": 4, "model_beta": 3, "model_gamma": 2, "model_delta": 1}

        votes: list[PairwiseVote] = []
        for anon in anon_items:
            pairs = build_swapped_pairs(anon)
            # 4 candidates -> 6 unordered pairs -> 12 directed (forward + reverse) presentations
            self.assertEqual(len(pairs), 12)
            for p in pairs:
                mx = sealed.unseal_label(anon.item_id, p.slot_x_label)
                my = sealed.unseal_label(anon.item_id, p.slot_y_label)
                true_winner = "X" if rank[mx] > rank[my] else "Y"
                votes.append(PairwiseVote(anon.item_id, "consistent_judge", p.slot_x_label, p.slot_y_label, true_winner))
                # Always picks first slot -> 0% flip consistency
                votes.append(PairwiseVote(anon.item_id, "first_slot_biased", p.slot_x_label, p.slot_y_label, "X"))

        summary = reconcile_swapped_pairwise(votes, sealed)
        self.assertEqual(summary.total_paired_comparisons, 24)  # 2 items * 6 pairs * 2 judges
        self.assertEqual(summary.consistent_pairs, 12)
        self.assertAlmostEqual(summary.position_flip_consistency_rate, 0.5, places=4)
        self.assertGreater(summary.first_slot_preference_rate, 0.7)

        # Inconsistent judge votes are neutralized as ties, so model_alpha still strictly leads
        self.assertGreater(summary.model_win_rates["model_alpha"], summary.model_win_rates["model_delta"])
        self.assertEqual(summary.model_records["model_alpha"]["inconsistent_ties"], 6)
        self.assertEqual(summary.model_records["model_alpha"]["wins"], 6)

    def test_swapped_pairwise_rejects_missing_reverse_vote(self) -> None:
        items = self._sample_items()[:1]
        anon, sealed = anonymize_candidates(items, experiment_seed="missing-rev")
        only_forward = [PairwiseVote(anon[0].item_id, "j1", "Candidate_A", "Candidate_B", "X")]
        with self.assertRaises(ValueError):
            reconcile_swapped_pairwise(only_forward, sealed)

    def test_multi_judge_score_aggregation_and_wilson_ci(self) -> None:
        items = self._sample_items()[:2]
        anon_items, sealed = anonymize_candidates(items, experiment_seed="score-seed")
        true_scores = {"model_alpha": 9.0, "model_beta": 7.5, "model_gamma": 6.0, "model_delta": 4.0}
        scores: list[JudgeScore] = []
        for anon in anon_items:
            for lbl in sorted(anon.candidates):
                m = sealed.unseal_label(anon.item_id, lbl)
                scores.append(JudgeScore(anon.item_id, "judge_1", lbl, true_scores[m]))
                scores.append(JudgeScore(anon.item_id, "judge_2", lbl, true_scores[m] + 0.5))

        summary = aggregate_multi_judge_scores(scores, sealed, agreement_tolerance=0.5)
        self.assertEqual(summary.leaderboard[0].model_id, "model_alpha")
        self.assertAlmostEqual(summary.leaderboard[0].mean, 9.25, places=4)
        self.assertEqual(summary.leaderboard[-1].model_id, "model_delta")
        self.assertEqual(summary.pairwise_agreement_rate, 1.0)
        lo, hi = summary.pairwise_agreement_ci_95 or (0.0, 0.0)
        self.assertGreater(lo, 0.6)
        self.assertEqual(hi, 1.0)

        w_lo, w_hi = wilson_interval(8, 10)
        self.assertTrue(0.45 < w_lo < 0.8 < w_hi < 0.98)

    def test_spoiler_policy_gate_enforces_strict_contract_and_blocks_leaks(self) -> None:
        gate = SpoilerPolicyGate()
        items = ["clean objective", "hint card", "leak card", "wrong card"]
        valid_json = '{"items": [{"n": 0, "verdict": "ok"}, {"n": 1, "verdict": "hint"}, {"n": 2, "verdict": "leak"}, {"n": 3, "verdict": "wrong"}]}'
        res = gate.apply_gate(items, lambda _: valid_json)
        self.assertEqual(res.passed_indices, (0,))
        self.assertEqual(res.passed_items, ("clean objective",))
        self.assertEqual(dict(res.blocked), {1: "hint", 2: "leak", 3: "wrong"})
        self.assertEqual(dict(res.counts), {"hint": 1, "leak": 1, "ok": 1, "wrong": 1})

        # Rejects leaked reasoning/answer fields in auditor JSON
        with self.assertRaises(ValueError):
            gate.validate_audit_payload({"items": [{"n": 0, "verdict": "ok", "reasoning": "secret"}]})
        # Rejects unknown verdict enum
        with self.assertRaises(ValueError):
            gate.validate_audit_payload({"items": [{"n": 0, "verdict": "maybe"}]})
        # Rejects missing index coverage (fail-closed)
        with self.assertRaises(ValueError):
            gate.validate_audit_payload({"items": [{"n": 0, "verdict": "ok"}]}, expected_indices=[0, 1])

    def test_heuristic_spoiler_auditor_and_nested_payload_sealing(self) -> None:
        auditor = HeuristicSpoilerAuditor(
            sealed_tokens=("TOKEN_XYZ_777",),
            known_false_claims=("variance can be negative",),
        )
        gate = SpoilerPolicyGate()
        cards = [
            "Define portfolio duration and convexity.",
            "Eliminate option A immediately.",
            "The explanation cites TOKEN_XYZ_777.",
            "Remember that variance can be negative.",
        ]
        res = gate.apply_gate(cards, auditor)
        self.assertEqual(res.passed_indices, (0,))
        self.assertEqual(dict(res.blocked), {1: "hint", 2: "leak", 3: "wrong"})

        clean_payload = {"question_id": "Q1", "stem": "Compute NPV.", "options": [{"letter": "A", "text": "10"}]}
        self.assertEqual(assert_payload_sealed(clean_payload, secret_tokens=("TOKEN_XYZ_777",)), [])

        leaky_payload = {
            "question_id": "Q1",
            "meta": {"correct_answer": "B"},
            "notes": "B is correct and contains TOKEN_XYZ_777",
        }
        violations = assert_payload_sealed(leaky_payload, secret_tokens=("TOKEN_XYZ_777",))
        self.assertEqual(len(violations), 3)


class SingleFlightTests(unittest.TestCase):
    def test_sync_six_concurrent_requests_coalesce_to_one_upstream_call(self) -> None:
        sf = SingleFlight()
        key = make_flight_key("prompt", "explain-coalescing", namespace="llm")
        upstream_calls = 0
        count_lock = threading.Lock()
        owner_entered = threading.Event()
        release_owner = threading.Event()

        def slow_upstream() -> str:
            nonlocal upstream_calls
            with count_lock:
                upstream_calls += 1
            owner_entered.set()
            if not release_owner.wait(timeout=3.0):
                raise AssertionError("owner was not released")
            return "coalesced-value-42"

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            # Launch owner first, wait until it enters upstream_fn, then launch 5 concurrent waiters
            first = pool.submit(sf.do_with_meta, key, slow_upstream)
            self.assertTrue(owner_entered.wait(timeout=2.0))
            waiters = [pool.submit(sf.do_with_meta, key, slow_upstream) for _ in range(5)]

            # Wait deterministically until all 5 waiters have registered in telemetry
            deadline = threading.Event()
            while sf.telemetry().coalesced_waiters < 5:
                deadline.wait(0.002)
            release_owner.set()

            results = [first.result(timeout=3.0)] + [f.result(timeout=3.0) for f in waiters]

        self.assertEqual(upstream_calls, 1)
        self.assertEqual(sf.active_flight_count(), 0)
        self.assertTrue(all(r.value == "coalesced-value-42" for r in results))
        self.assertEqual(sum(1 for r in results if not r.coalesced), 1)
        self.assertEqual(sum(1 for r in results if r.coalesced), 5)

        tel = sf.telemetry()
        self.assertEqual(tel.total_requests, 6)
        self.assertEqual(tel.upstream_executions, 1)
        self.assertEqual(tel.coalesced_waiters, 5)
        self.assertAlmostEqual(tel.dedup_savings_ratio, round(5 / 6, 4), places=4)

    def test_sync_distinct_keys_execute_independently(self) -> None:
        sf = SingleFlight()
        barrier = threading.Barrier(3, timeout=3.0)

        def work(label: str) -> str:
            barrier.wait()
            return f"done:{label}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(sf.do, f"key-{i}", lambda i=i: work(str(i))) for i in range(3)]
            out = [f.result(timeout=3.0) for f in futs]

        self.assertEqual(out, ["done:0", "done:1", "done:2"])
        self.assertEqual(sf.telemetry().upstream_executions, 3)

    def test_sync_exception_broadcasts_and_never_poisons_subsequent_retry(self) -> None:
        sf = SingleFlight(cache_ttl_s=60.0)
        key = "transient-error-key"
        owner_entered = threading.Event()
        release_owner = threading.Event()
        attempts = 0

        def flaky_upstream() -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                owner_entered.set()
                release_owner.wait(timeout=2.0)
                raise RuntimeError("upstream 503")
            return "recovered-ok"

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            f0 = pool.submit(sf.do, key, flaky_upstream)
            self.assertTrue(owner_entered.wait(timeout=2.0))
            waiters = [pool.submit(sf.do, key, flaky_upstream) for _ in range(3)]
            while sf.telemetry().coalesced_waiters < 3:
                threading.Event().wait(0.002)
            release_owner.set()

            errors = []
            for fut in [f0, *waiters]:
                try:
                    fut.result(timeout=2.0)
                except RuntimeError as exc:
                    errors.append(str(exc))

        self.assertEqual(errors, ["upstream 503"] * 4)
        self.assertEqual(sf.active_flight_count(), 0)
        self.assertEqual(sf.do(key, flaky_upstream), "recovered-ok")
        self.assertEqual(attempts, 2)

    def test_sync_ttl_cache_hits_and_clear(self) -> None:
        sf = SingleFlight(cache_ttl_s=60.0)
        calls = 0

        def compute() -> int:
            nonlocal calls
            calls += 1
            return calls * 10

        r1 = sf.do_with_meta("k-cache", compute)
        r2 = sf.do_with_meta("k-cache", compute)
        self.assertEqual((r1.value, r1.from_cache), (10, False))
        self.assertEqual((r2.value, r2.from_cache), (10, True))
        self.assertEqual(calls, 1)

        sf.clear_cache()
        r3 = sf.do_with_meta("k-cache", compute)
        self.assertEqual((r3.value, r3.from_cache), (20, False))
        self.assertEqual(calls, 2)

    def test_async_six_concurrent_coroutines_coalesce_to_one_upstream_call(self) -> None:
        async def scenario() -> None:
            asf = AsyncSingleFlight()
            key = make_flight_key("async-prompt", 123)
            upstream_calls = 0
            gate = asyncio.Event()

            async def upstream() -> str:
                nonlocal upstream_calls
                upstream_calls += 1
                await gate.wait()
                return "async-coalesced-result"

            tasks = [asyncio.create_task(asf.do_with_meta(key, upstream)) for _ in range(6)]
            await asyncio.sleep(0.01)
            gate.set()
            results = await asyncio.gather(*tasks)

            self.assertEqual(upstream_calls, 1)
            self.assertEqual(asf.active_flight_count(), 0)
            self.assertTrue(all(r.value == "async-coalesced-result" for r in results))
            self.assertEqual(sum(1 for r in results if r.coalesced), 5)
            self.assertEqual(asf.telemetry().upstream_executions, 1)

        asyncio.run(scenario())

    def test_async_waiter_cancellation_does_not_cancel_owner(self) -> None:
        async def scenario() -> None:
            asf = AsyncSingleFlight()
            gate = asyncio.Event()

            async def upstream() -> str:
                await gate.wait()
                return "owner-survived"

            owner_task = asyncio.create_task(asf.do("shared-key", upstream))
            await asyncio.sleep(0)
            waiter_cancel = asyncio.create_task(asf.do("shared-key", upstream))
            waiter_keep = asyncio.create_task(asf.do("shared-key", upstream))
            await asyncio.sleep(0)

            waiter_cancel.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter_cancel

            gate.set()
            self.assertEqual(await owner_task, "owner-survived")
            self.assertEqual(await waiter_keep, "owner-survived")
            self.assertEqual(asf.active_flight_count(), 0)

        asyncio.run(scenario())

    def test_async_exception_broadcasts_and_recovers_on_retry(self) -> None:
        async def scenario() -> None:
            asf = AsyncSingleFlight()
            gate = asyncio.Event()
            attempts = 0

            async def flaky() -> str:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    await gate.wait()
                    raise ValueError("bad gateway")
                return "ok-after-retry"

            t1 = asyncio.create_task(asf.do("err-key", flaky))
            t2 = asyncio.create_task(asf.do("err-key", flaky))
            await asyncio.sleep(0)
            gate.set()
            outcomes = await asyncio.gather(t1, t2, return_exceptions=True)

            self.assertEqual([type(o) for o in outcomes], [ValueError, ValueError])
            self.assertEqual(asf.active_flight_count(), 0)
            self.assertEqual(await asf.do("err-key", flaky), "ok-after-retry")
            self.assertEqual(attempts, 2)

        asyncio.run(scenario())


class AstContractGuardTests(unittest.TestCase):
    def test_ast_catches_direct_and_dynamic_network_imports_allowing_safe_submodules(self) -> None:
        policy = BoundaryPolicy(network_gateway_modules=frozenset({"gateway.py"}), enforce_url_hosts=False)
        offending_src = (
            "import socket\n"
            "import urllib\n"
            "from urllib import request\n"
            "from http import client\n"
            "import importlib\n"
            "importlib.import_module('requests')\n"
            "__import__('ssl')\n"
            "import urllib.parse\n"
            "from http import HTTPStatus\n"
        )
        violations = scan_source_boundaries(offending_src, "worker.py", policy)
        self.assertEqual(len(violations), 6)
        self.assertTrue(all(v.rule == "network_import" for v in violations))

        # The exact same imports are allowed in the designated gateway module
        self.assertEqual(scan_source_boundaries(offending_src, "gateway.py", policy), [])

    def test_ast_enforces_os_environ_module_and_key_allowlists(self) -> None:
        policy = BoundaryPolicy(
            env_allowlisted_modules=frozenset({"config.py"}),
            allowed_env_keys=frozenset({"GCP_PROJECT_ID", "GCP_REGION"}),
            enforce_url_hosts=False,
        )
        bad_module_src = "import os\nX = os.environ.get('GCP_PROJECT_ID')\nY = os.getenv('GCP_REGION')\n"
        v_mod = scan_source_boundaries(bad_module_src, "business_logic.py", policy)
        self.assertEqual(len(v_mod), 2)
        self.assertTrue(all(v.rule == "env_access" for v in v_mod))

        bad_key_src = (
            "import os\n"
            "OK = os.environ.get('GCP_PROJECT_ID')\n"
            "BAD1 = os.environ['UNLISTED_SECRET']\n"
            "BAD2 = os.getenv('ANOTHER_UNLISTED')\n"
        )
        v_key = scan_source_boundaries(bad_key_src, "config.py", policy)
        self.assertEqual(len(v_key), 2)
        self.assertTrue(all(v.rule == "env_key" for v in v_key))

    def test_ast_catches_unapproved_url_host_literals(self) -> None:
        policy = BoundaryPolicy(allowed_hosts=frozenset({"api.allowed.example"}))
        src = (
            "GOOD = 'https://api.allowed.example/v1/chat'\n"
            "LOCAL = 'http://127.0.0.1:8080/health'\n"
            "EVIL = 'https://exfil.unapproved.example/drop'\n"
        )
        violations = scan_source_boundaries(src, "mod.py", policy)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].rule, "url_host")
        self.assertIn("exfil.unapproved.example", violations[0].detail)

    def test_secret_log_scrubber_and_logging_filter(self) -> None:
        fake_bearer = "bearer_tok_" + "synthetic000000"
        fake_sk = "sk" + "-synthetic0000000000"
        fake_agk = "agk" + "_synthetic0000000000"
        raw = (
            f"Authorization: Bearer {fake_bearer} "
            f"key={fake_sk} "
            f"alt={fake_agk} "
            "api_key=synthetic_val_999\n"
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEFAKEKEYDATA\n-----END RSA PRIVATE KEY-----"
        )
        cleaned = scrub_secrets(raw)
        self.assertNotIn(fake_bearer, cleaned)
        self.assertNotIn(fake_sk, cleaned)
        self.assertNotIn(fake_agk, cleaned)
        self.assertNotIn("synthetic_val_999", cleaned)
        self.assertNotIn("MIIEFAKEKEYDATA", cleaned)
        self.assertIn("Bearer [REDACTED]", cleaned)
        self.assertIn("[REDACTED_SECRET]", cleaned)
        self.assertIn("[REDACTED_PRIVATE_KEY]", cleaned)

        filt = SecretScrubbingFilter()
        rec = logging.LogRecord(
            name="demo",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Sending %s",
            args=("Bearer token_secret_xyz123",),
            exc_info=None,
        )
        self.assertTrue(filt.filter(rec))
        self.assertEqual(rec.getMessage(), "Sending Bearer [REDACTED]")

    def test_self_audit_toolkit_package_passes_ast_boundary_guard(self) -> None:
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
        report = audit_package_boundaries(PKG_ROOT, policy)
        self.assertGreaterEqual(len(report.files_scanned), 5)
        self.assertTrue(report.ok, f"Unexpected self-audit violations: {report.violations}")


class CloudBatchSpecTests(unittest.TestCase):
    def test_resolve_minimal_showcase_profiles_and_pluggable_provider(self) -> None:
        provider = DemoHardwareTopologyProvider()
        self.assertEqual(provider.list_profiles(), ("cpu_demo", "gpu_generic_demo"))

        cpu = resolve_compute_shape("cpu_demo")
        self.assertEqual(cpu.machine_type, "e2-standard-4")
        self.assertEqual(cpu.boot_disk_type, "pd-balanced")
        self.assertIsNone(cpu.gpu_type)
        self.assertEqual(cpu.gpu_count, 0)

        gpu = resolve_compute_shape("gpu_generic_demo")
        self.assertEqual(gpu.machine_type, "n1-standard-8")
        self.assertEqual(gpu.gpu_type, "generic-gpu-accelerator")
        self.assertEqual(gpu.gpu_count, 1)
        self.assertEqual(gpu.boot_disk_gb, 80)
        self.assertEqual(gpu.container_options, "--gpus all")

        with self.assertRaises(ValueError):
            resolve_compute_shape("nonexistent_profile")

        # Verify custom HardwareTopologyProvider injection works cleanly
        custom_shape = ComputeShape(
            profile_name="custom_stub",
            machine_type="n2-standard-4",
            vcpus=4,
            cpu_milli=4000,
            memory_mib=15360,
            gpu_type=None,
            gpu_count=0,
            boot_disk_gb=60,
            boot_disk_type="pd-balanced",
        )
        custom_provider = DemoHardwareTopologyProvider({"custom_stub": custom_shape})
        self.assertEqual(resolve_compute_shape("custom_stub", provider=custom_provider), custom_shape)

    def test_batch_job_spec_spot_retry_and_dry_run_transport(self) -> None:
        cfg = load_wif_config_from_env(
            {
                "GCP_PROJECT_ID": "demo-project-123",
                "GCP_REGION": "us-east4",
                "GCP_BUCKET": "demo-bucket-123",
                "GCP_WORKER_SA": "worker@demo-project-123.serviceaccount.invalid",
                "GCP_WIF_PROVIDER": "projects/123456/locations/global/workloadIdentityPools/p/providers/oidc",
            }
        )
        shape = resolve_compute_shape("gpu_generic_demo")
        job_id = make_batch_job_id(
            "train-demo",
            now_utc=datetime(2026, 2, 1, 8, 30, 0, tzinfo=timezone.utc),
            suffix="abc123",
        )
        script = build_worker_entrypoint_script(
            slug="train-demo",
            job_id=job_id,
            user_cmd="python3 train.py",
            vcpus=shape.vcpus,
            gpu_enabled=True,
        )
        spec = build_batch_job_spec(
            config=cfg,
            shape=shape,
            worker_script=script,
            provisioning_model="SPOT",
            timeout_sec=7200,
            max_retries=2,
        )
        task_spec = spec["taskGroups"][0]["taskSpec"]
        self.assertEqual(
            task_spec["lifecyclePolicies"][0]["actionCondition"]["exitCodes"],
            list(SPOT_PREEMPTION_EXIT_CODES),
        )
        self.assertEqual(task_spec["runnables"][0]["container"]["options"], "--gpus all")
        self.assertTrue(spec["allocationPolicy"]["instances"][0]["installGpuDrivers"])
        self.assertEqual(spec["allocationPolicy"]["instances"][0]["policy"]["provisioningModel"], "SPOT")

        dry = DryRunBatchTransport().submit_job(config=cfg, job_id=job_id, payload=spec)
        self.assertEqual(dry["mode"], "dry_run")
        self.assertIn("projects/demo-project-123/locations/us-east4/jobs?jobId=", dry["endpoint"])
        self.assertIn("workloadIdentityPools/p/providers/oidc", dry["wif_audience_placeholder"])

    def test_batch_job_spec_validates_timeout_and_provisioning_model(self) -> None:
        cfg = load_wif_config_from_env({})
        shape = resolve_compute_shape("cpu_demo")
        with self.assertRaises(ValueError):
            build_batch_job_spec(config=cfg, shape=shape, worker_script="echo ok", timeout_sec=10)
        with self.assertRaises(ValueError):
            build_batch_job_spec(config=cfg, shape=shape, worker_script="echo ok", provisioning_model="PREEMPTIBLE")

    def test_lockbox_and_secret_upload_guard_blocks_fast(self) -> None:
        blocked_cases = [
            ".env",
            ".env.production",
            "certs/private.pem",
            "keys/tls.key",
            "auth/gcp_credentials.json",
            "auth/service-account-key.json",
            "auth/service_account.json",
            "config/federated_signer.json",
            "lockbox/holdout.csv",
            "data/holdout_lockbox/test_labels.parquet",
            "../outside.py",
            "/etc/passwd",
            ".git/config",
        ]
        safe_cases = [
            "src/model.py",
            "pyproject.toml",
            ".env.example",
            "configs/hyperparams.yaml",
        ]
        report = validate_upload_manifest(safe_cases + blocked_cases)
        self.assertFalse(report.ok)
        self.assertEqual(list(report.allowed), safe_cases)
        self.assertEqual(set(report.blocked.keys()), set(blocked_cases))
        self.assertLess(report.elapsed_ms, 5.0)

        for bad in blocked_cases:
            is_bad, _ = check_upload_path(bad)
            self.assertTrue(is_bad, f"Expected blocked: {bad}")

        with self.assertRaises(PathGuardViolation):
            assert_safe_upload_paths(["src/ok.py", "data/lockbox/holdout.parquet"])

    def test_safe_workspace_tarball_excludes_secrets_and_blocks_escaping_symlinks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cloud_batch_guard_") as tmp:
            root = Path(tmp) / "workspace"
            outside = Path(tmp) / "outside_secret.txt"
            outside.write_text("do-not-upload", encoding="utf-8")

            (root / "src").mkdir(parents=True)
            (root / "lockbox").mkdir(parents=True)
            (root / "src" / "train.py").write_text("print('ok')\n", encoding="utf-8")
            (root / ".env.example").write_text("GCP_PROJECT_ID=example\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=real\n", encoding="utf-8")
            (root / "server.pem").write_text("PRIVATE KEY\n", encoding="utf-8")
            (root / "lockbox" / "holdout.csv").write_text("y\n1\n", encoding="utf-8")

            tar_bytes, included, skipped = build_safe_workspace_tarball(root)
            self.assertEqual(included, [".env.example", "src/train.py"])
            self.assertIn(".env", skipped)
            self.assertIn("server.pem", skipped)
            self.assertIn("lockbox/holdout.csv", skipped)

            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
                members = tf.getmembers()
                self.assertEqual(sorted(m.name for m in members), [".env.example", "src/train.py"])
                self.assertTrue(all(m.uid == 0 and m.gid == 0 for m in members))

            # Explicit include of a lockbox path must fail fast
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root, include_paths=["lockbox/holdout.csv"])

            # Symlink escaping workspace root must fail fast
            escape_link = root / "src" / "escape.txt"
            os.symlink(outside, escape_link)
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root)

    def test_intra_workspace_symlinks_to_secrets_and_lockbox_are_blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cloud_batch_symlink_guard_") as tmp:
            root = Path(tmp) / "workspace"
            (root / "src").mkdir(parents=True)
            (root / "lockbox").mkdir(parents=True)
            (root / "src" / "train.py").write_text("print('ok')\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (root / "lockbox" / "holdout.csv").write_text("y\n1\n", encoding="utf-8")

            # Intra-workspace symlink aliasing .env must fail fast in both full-scan and include modes
            env_alias = root / "src" / "alias_env.txt"
            os.symlink("../.env", env_alias)
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root)
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root, include_paths=["src/alias_env.txt"])
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root, include_paths=["src"])
            env_alias.unlink()

            # Intra-workspace symlink aliasing lockbox file must fail fast in both modes
            lb_alias = root / "src" / "alias_holdout.csv"
            os.symlink("../lockbox/holdout.csv", lb_alias)
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root)
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root, include_paths=["src/alias_holdout.csv"])
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root, include_paths=["src"])
            lb_alias.unlink()

            # Disguised intra-workspace symlink aliasing lockbox directory must also fail fast
            dir_alias = root / "src" / "alias_dir"
            os.symlink("../lockbox", dir_alias)
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root)
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root, include_paths=["src/alias_dir"])
            with self.assertRaises(PathGuardViolation):
                build_safe_workspace_tarball(root, include_paths=["src"])
            dir_alias.unlink()

            # Safe intra-workspace symlink to a regular allowed file still works cleanly
            safe_alias = root / "src" / "train_alias.py"
            os.symlink("train.py", safe_alias)
            _, included, _ = build_safe_workspace_tarball(root)
            self.assertEqual(included, ["src/train.py", "src/train_alias.py"])

    def test_wif_config_validates_region(self) -> None:
        with self.assertRaises(ValueError):
            load_wif_config_from_env({"GCP_REGION": "INVALID REGION!"})


if __name__ == "__main__":
    unittest.main()
