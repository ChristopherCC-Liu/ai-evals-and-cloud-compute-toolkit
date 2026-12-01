> [!NOTE]
> **脱敏展示版（Sanitized Showcase · All Rights Reserved · 非开源仅供招聘与技术审阅）**：个人 AI 多评委盲评、单飞并发控制、AST 边界静态守卫与云端批处理编排工具集，全部示例采用 RFC 2606 占位符（`.invalid`）与离线模拟传输层一键复现。
> *Sanitized Showcase (All Rights Reserved — Non-Open-Source, Portfolio Inspection & Evaluation Only): Personal toolkit for position-debiased blind LLM evaluation, single-flight coalescing, AST boundary linting, and abridged keyless cloud batch spec generation, running offline with RFC 2606 `.invalid` placeholders.*

# AI Evals & Cloud Compute Toolkit
# 多智能体盲评、单飞并发、AST 边界护栏与无密钥云端批处理工具集

A zero-dependency (Python 3.11+ stdlib core) engineering toolkit providing four reusable AI infrastructure modules plus a public-source SaaS data-residency audit framework:

1. **Multi-Judge Position-Debiased Blind Evaluation & Spoiler Gate** (`blind_eval.py`)
2. **Thread-Safe & `asyncio` Single-Flight Request Coalescing** (`single_flight.py`)
3. **AST-Enforced Architectural Boundary Linter & Secret Log Scrubber** (`ast_contract_guard.py`)
4. **Abridged Cloud Batch Spec Builder & Fail-Fast Pre-Upload Secret & Lockbox Path Guard** (`cloud_batch_spec.py`)
5. **Public-Source AI SaaS Data-Residency Audit Framework** ([SAAS_DATA_RESIDENCY_AUDIT_FRAMEWORK.md](./SAAS_DATA_RESIDENCY_AUDIT_FRAMEWORK.md))

---

## Architecture Overview / 架构总览

```mermaid
flowchart TB
    subgraph Eval["1. Evaluation & Sealing (blind_eval.py)"]
        E1["Deterministic Label Randomizer<br/>Candidate_A..F + SealedMappingTable"] --> E2["Swapped X/Y Pairwise Judge<br/>Flip Consistency + Wilson 95% CI"]
        E3["Independent Spoiler / Policy Gate<br/>ok | hint | leak | wrong"]
    end

    subgraph Concurrency["2. Runtime Concurrency (single_flight.py)"]
        C1["N Concurrent Identical Requests<br/>(Threads / asyncio)"] --> C2["SingleFlight / AsyncSingleFlight<br/>1 Upstream Call + Shared Result/Error"]
    end

    subgraph Guard["3. Static & Log Hygiene (ast_contract_guard.py)"]
        G1["ast.parse Package Scanner<br/>Network Gateway + os.environ Allowlist"]
        G2["SecretScrubbingFilter<br/>sk-* / Bearer / PEM Redaction"]
    end

    subgraph Cloud["4. Elastic Compute (cloud_batch_spec.py)"]
        B1["Fail-Fast Pre-Upload Secret & Lockbox Guard<br/>Blocks .env / *.pem / lockbox/ + Symlink Aliases"] --> B2["Pluggable HardwareTopologyProvider<br/>2 Showcase Profiles (cpu_demo / gpu_generic_demo)"]
        B2 --> B3["Keyless WIF Placeholder + Cloud Batch Spec<br/>Spot Retry Exit Codes 50001/50002"]
    end
```

---

## 专有逻辑与护城河脱敏说明 / Proprietary Moat & Redaction Scope

为保护个人长期沉淀的工程护城河与核心调度资产，本公开审阅仓库严格区分**“公开展示的通用架构原语”**与**“保留不公开的专有生产实现”**：

| 维度 / Dimension | 本仓库公开展示范围 / Demonstrated in Showcase | 已抽离保留的专有护城河 / Withheld Proprietary Moat |
| :--- | :--- | :--- |
| **算力拓扑与驱动适配 (`cloud_batch_spec.py`)** | 可插拔 `HardwareTopologyProvider` 协议接口、`cpu_demo` / `gpu_generic_demo` 两档极简参考规格、Spot 抢占专属重试码 `[50001, 50002]`、以及完整的上传前 Secret/Lockbox/Symlink 隔离守卫 | 多代加速卡与 Hyperdisk 机型拓扑映射矩阵、宿主机驱动到 CUDA/PyTorch Wheel 自动锁版本垫片（Auto-Pinning Shim）、动态 `/dev/shm` 容量调优曲线、以及线上无密钥 WIF OIDC JWT 签发与 STS 令牌交换重试编排 |
| **多评委盲评与反剧透 (`blind_eval.py`)** | 确定性候选匿名化、正反 `X/Y` 对调消偏、Wilson 95% 置信区间聚合、以及 `ok \| hint \| leak \| wrong` 失败关闭校验协议 | 领域定制的多轮评委评测提示词模板（Evaluation Prompt Templates）、多档模型成本/质量路由权重、以及线上隔离式反剧透审核提示词库 |
| **单飞并发与 AST 守卫** | 完整可运行的线程安全/`asyncio` 单飞合并器、静态 AST 边界扫描器与日志脱敏过滤器 | 业务侧多租户限流配额策略与线上中继容灾切换表 |

---

## Module Reference / 核心模块说明

| Module | Core Capabilities | Key Guarantees |
| :--- | :--- | :--- |
| `src/ai_infra_toolkit/blind_eval.py` | Per-item salted SHA-256 candidate anonymization (`Candidate_A..F`), swapped `(X, Y)` / `(Y, X)` pairwise reconciliation, Wilson 95% CI agreement & leaderboard unsealing, independent `ok \| hint \| leak \| wrong` Spoiler/Policy-Leakage Gate, nested payload sealing checker | Judges never see model IDs; order-flipped votes are neutralized to `inconsistent_tie`; fail-closed gate blocks non-`ok` items and rejects leaked reasoning fields |
| `src/ai_infra_toolkit/single_flight.py` | `SingleFlight` (thread-safe `Lock` + `Event`) and `AsyncSingleFlight` (`asyncio.Future` + `asyncio.shield`), deterministic SHA-256 key builder, optional TTL cache, real-time dedup & saved-latency telemetry | `N` concurrent identical calls collapse into `1` upstream execution; exceptions broadcast cleanly and are never cached; cancelled async waiters never abort the shared owner |
| `src/ai_infra_toolkit/ast_contract_guard.py` | Static `ast.parse` package linter checking network imports (including `__import__` / `importlib.import_module`), `os.environ` / `os.getenv` module & key allowlists, URL host literals, plus `scrub_secrets()` and `SecretScrubbingFilter` | Enforces single-gateway network isolation statically without monkey-patching; scrubs `sk-*`, `Bearer`, `Basic`, and PEM private key blocks from logs |
| `src/ai_infra_toolkit/cloud_batch_spec.py` | Pluggable `HardwareTopologyProvider` interface with 2 minimal showcase profiles (`cpu_demo`, `gpu_generic_demo`), Spot-only retry `[50001, 50002]`, keyless WIF placeholder env config, fail-fast pre-upload secret & lockbox path guard, and symlink-safe workspace tarball builder | Fully offline dry-run spec generation via `DryRunBatchTransport`; blocks `.env`, `*.pem`, `*credentials*.json`, `*service[_-]?account*.json`, `lockbox/`, traversal (`..`), and escaping or secret-aliasing symlinks before upload |
| `SAAS_DATA_RESIDENCY_AUDIT_FRAMEWORK.md` | Five-layer AI SaaS data residency decomposition (Storage vs. AI Inference/ASR vs. Subprocessors vs. Model-Training Opt-Out/ZDR vs. Cross-Region Routing Pitfalls) + Two-Pass `Scout -> Skeptical Reviewer` protocol | Vendor-agnostic compliance methodology with verbatim citation schema and URL liveness checks |

---

## Quickstart / 快速运行

All demos and tests run **fully offline** using Python 3.11+ standard library only (zero API keys, zero cloud charges, zero external dependencies required):

```bash
# 1. Run the deterministic end-to-end showcase demo
PYTHONPATH=src python3 examples/run_toolkit_demo.py

# 2. Run the full unit test suite (including live multi-thread & asyncio concurrency tests)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

For optional live cloud SDK integration, copy `.env.example` to `.env` (gitignored) and install optional cloud dependencies (`pip install -e ".[cloud]"`). Never commit `.env` or credential files.

---

## Repository Layout / 目录结构

```text
ai-evals-and-cloud-compute-toolkit/
├── README.md
├── LICENSE
├── SAAS_DATA_RESIDENCY_AUDIT_FRAMEWORK.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── src/
│   └── ai_infra_toolkit/
│       ├── __init__.py
│       ├── blind_eval.py
│       ├── single_flight.py
│       ├── ast_contract_guard.py
│       └── cloud_batch_spec.py
├── examples/
│   └── run_toolkit_demo.py
└── tests/
    └── test_toolkit.py
```

---

## Sanitization, Security & Rights Notice / 脱敏、安全与版权声明

- **All Rights Reserved (Non-Open-Source)**: See [`LICENSE`](./LICENSE). Viewing and local verification are permitted for recruitment and technical interview review only.
- **Zero Secrets / Cloud Identifiers**: All GCP project IDs, buckets, service accounts, and WIF pool providers use explicit RFC 2606 `.invalid` placeholder env vars (`GCP_PROJECT_ID`, `GCP_BUCKET`, `GCP_WIF_PROVIDER`).
- **Synthetic Fixtures Only**: All evaluation items, test prompts, and SaaS comparison tables are entirely synthetic.
- **Self-Audited Boundaries**: The test suite runs `ast_contract_guard.audit_package_boundaries()` on `src/ai_infra_toolkit/` itself to verify zero unauthorized network imports and allowlisted `os.environ` access.
