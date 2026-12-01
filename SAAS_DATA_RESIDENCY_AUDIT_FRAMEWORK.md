# Public-Source AI SaaS Data-Residency Audit Framework
# AI SaaS 数据驻留与合规审计方法论（通用公开资料版）

> [!NOTE]
> This framework is a **generic, vendor-agnostic compliance methodology** for auditing external AI SaaS products using publicly verifiable documentation, Data Processing Addenda (DPAs), subprocessor registries, and cloud architecture specifications. All examples below use synthetic placeholders (`Vendor Alpha`, `Vendor Beta`).

---

## 1. Why Marketing "Data Residency" Badges Fail Technical Audits

Enterprise and regulated-sector buyers frequently encounter SaaS marketing claims such as *"Full Regional Data Residency"* or *"Your Data Stays in Region X"*. In modern AI-enabled SaaS applications, those claims often describe **only the primary relational database or object store**, while silently routing user prompts, audio recordings, PDFs, or embeddings across international borders during AI inference, speech-to-text transcription, or observability logging.

A defensible procurement or security audit MUST decompose data residency across **five independent technical layers** rather than treating residency as a single boolean checkbox.

---

## 2. The Five-Layer Decomposition Matrix

| Layer | What Moves Here | Typical Silent Failure Mode | Minimum Evidence Required |
| :--- | :--- | :--- | :--- |
| **L1. Primary Storage Residency** | Relational DB rows, uploaded files, object storage, snapshots, automated backups, audit logs | Primary DB is pinned to `Region-A`, while disaster-recovery backups or support-ticket attachments replicate to `Region-B` | Named cloud region(s) in DPA / Security Annex covering primary DB **and** backups |
| **L2. AI Inference & Transcription Residency** | LLM prompt/completion payloads, ASR/STT audio transcription, OCR, vector embeddings, reranking | App backend sits in `Region-A`, but calls a US-only or multi-region foundation model API or third-party transcription API | Explicit statement of inference/ASR processing region + endpoint type |
| **L3. Subprocessor & Downstream Chain** | Cloud IaaS, foundation-model providers, voice/ASR APIs, analytics, error trackers, email/CDN relays | SaaS vendor lists only its direct cloud host on the marketing page, omitting nested AI APIs or logging subprocessors | Current subprocessor registry URL with entity name, processing purpose, and country/region |
| **L4. Model-Training Opt-Out & Zero Data Retention (ZDR)** | Prompts, completions, fine-tuning corpora, abuse-monitoring logs, human-review queues | "We do not train on your data" holds for the SaaS vendor, but upstream LLM API retains prompts for 30 days for abuse monitoring | Contractual DPA clause covering **both** vendor non-training and upstream API non-training + retention window (ZDR vs. N-day log retention) |
| **L5. Cloud Cross-Region Routing Pitfalls** | Managed AI inference profiles, automatic regional failover, CDN edge caching, global load balancers | Using a cloud provider's default **"global" or "cross-region inference profile"** dynamically bursts requests out of the customer's region during capacity spikes | Architecture/DPA confirmation that traffic is pinned strictly to **single-region endpoints** (no global routing fallback) |

---

## 3. Deep Dive: Cloud Cross-Region Routing Pitfalls

A common engineering blind spot occurs when a SaaS vendor hosts its application in a compliant cloud region (for example, Sydney, Frankfurt, or Tokyo) and integrates with a hyperscaler's managed foundation-model gateway:

1. **Global / Cross-Region Inference Profiles**: Several major cloud AI gateways default to multi-region or global routing pools to maximize throughput and avoid regional quota exhaustion. Even when the API call originates in `Region-A`, the prompt payload and generated completion may be processed transiently on GPUs in another continent.
2. **Silent Fallback on Capacity Exhaustion**: Some architectures pin the primary endpoint to a local region but configure automatic failover to a global pool on HTTP `429`/`503`. Unless explicitly disabled, peak-hour bursts break strict residency guarantees.
3. **Edge & Observability Leakage**: Even when LLM inference is strictly regional, third-party APM traces, prompt-evaluation platforms, or CDN edge caches may ingest raw prompt strings outside the boundary unless PII scrubbing or regional collectors are enforced.

**Audit Rule**: Never mark **L2 (AI Inference Residency)** or **L5 (Cross-Region Routing)** as compliant unless the vendor explicitly documents **regional endpoint pinning** and **zero-data-retention (ZDR) / non-training terms** for every AI subprocessor in the chain.

---

## 4. Two-Pass `Scout -> Skeptical Reviewer` Verification Protocol

Single-pass research routinely suffers from confirmation bias, stale cached pages, or paraphrased marketing claims masquerading as contractual commitments. Use a strict **two-pass independent verification workflow**:

```mermaid
flowchart LR
    A["Pass 1: Scout<br/>(Public Docs, DPA, Subprocessors,<br/>Trust Portal, Architecture Pages)"] --> B["Structured Evidence Bundle<br/>(Exact URLs + Verbatim Quotes<br/>+ Clause/Section Numbers)"]
    B --> C["Pass 2: Independent Skeptical Reviewer<br/>(No Marketing Paraphrasing)"]
    C --> D{"Automated & Manual Gates:<br/>1. HTTP URL Liveness<br/>2. Verbatim Quote Match<br/>3. L1-L5 Gap Audit"}
    D -- "Verified" --> E["Graded Compliance Verdict<br/>(Tier A / B / C / D)"]
    D -- "Unsupported / Stale / Ambiguous" --> F["Downgrade to Unverified<br/>+ Escalate Vendor Questionnaire"]
```

### Pass 1: Scout (Collection & Extraction)
- Collect primary authoritative sources only: **Data Processing Addendum (DPA)**, **Privacy Policy**, **Subprocessor List**, **Trust / Security Whitepaper**, and **AI Feature Documentation**.
- For every L1–L5 claim, record:
  - `source_url`: canonical public HTTPS URL.
  - `retrieved_utc`: ISO-8601 timestamp.
  - `section_ref`: exact section/clause header (e.g., `"DPA Section 6.2 — International Transfers"`).
  - `verbatim_quote`: exact, unaltered quote (<= 80 words) supporting or contradicting the claim.
- Explicitly flag **silence**: if a vendor mentions storage region (`L1`) but says nothing about AI inference region (`L2`), record `"NOT_DISCLOSED"` rather than assuming `L2 == L1`.

### Pass 2: Independent Skeptical Reviewer (Adversarial Verification)
A second reviewer (or isolated auditor agent that did **not** author Pass 1) verifies every record against four fail-closed gates:
1. **URL Liveness Check**: Verify each cited URL returns HTTP `200` (not `404`, soft-404 redirect to homepage, or dead anchor) and matches the vendor's official domain.
2. **Verbatim Clause Fidelity**: Confirm the `verbatim_quote` actually appears in the cited document and is not selectively truncated to omit a carve-out (e.g., *"except where required for AI features or support"*).
3. **Contractual vs. Marketing Separation**: Distinguish binding DPA/MSA commitments from blog posts or FAQ pages. A marketing FAQ alone cannot earn `Tier A`.
4. **Cross-Layer Consistency Check**: Cross-reference the subprocessor registry (`L3`) against storage/inference claims (`L1`/`L2`). If a US-headquartered AI API appears in `L3` with no regional-endpoint addendum, downgrade `L2` and `L5`.

---

## 5. Evidence Grading Matrix

| Grade | Label | Criteria |
| :--- | :--- | :--- |
| **Tier A** | **Contractually Verified** | Binding DPA/Terms explicitly pin L1 storage **and** L2 AI inference/ASR to target region, list all L3 subprocessors, guarantee L4 non-training + ZDR, and prohibit L5 cross-region inference fallback. |
| **Tier B** | **Publicly Documented (Needs DPA Confirmation)** | Official security/architecture docs confirm regional pinning and non-training, but contractual DPA annex or ZDR rider is gated behind enterprise sales. |
| **Tier C** | **Partial Residency / Cross-Border AI Processing** | L1 primary storage is regional, but L2 AI inference/transcription or L3 subprocessors process payloads outside the region (or rely on global inference profiles). |
| **Tier D** | **Unverified / Non-Compliant** | Missing subprocessor list, dead/missing DPA links, silent on AI training opt-out, or documented cross-border retention without safeguards. |

---

## 6. Synthetic Worked Example (`Vendor Alpha` vs. `Vendor Beta`)

*(Illustrative synthetic comparison demonstrating how the five-layer matrix exposes hidden gaps.)*

| Dimension | `Vendor Alpha` (Synthetic) | `Vendor Beta` (Synthetic) |
| :--- | :--- | :--- |
| **L1. Primary Storage** | Pinned to target region (`Region-AP-1`) including encrypted backups *(DPA §4.1)* | Pinned to target region (`Region-AP-1`) *(Security FAQ §2)* |
| **L2. AI Inference / ASR** | Regional LLM endpoint pinned in `Region-AP-1`; zero cross-border audio routing *(AI Addendum §2.3)* | Uses managed cloud "global inference profile" for peak throughput *(Subprocessor Note #4)* |
| **L3. Subprocessor Chain** | Full table published with entity, role, region, and change-notice RSS | Lists cloud IaaS host only; omits speech-to-text API provider |
| **L4. Training Opt-Out & ZDR** | Contractual non-training + 0-day upstream prompt retention (ZDR enabled) *(DPA Annex B)* | Vendor does not train; upstream API retains abuse logs for 30 days outside region |
| **L5. Cross-Region Routing** | Global fallback disabled by policy; regional capacity returns HTTP 429 instead of bursting abroad | Auto-failover to cross-region endpoints enabled by default |
| **Final Audit Grade** | **Tier A (Contractually Verified)** | **Tier C (Storage-Only Residency; Cross-Border AI Routing)** |

---

## 7. Reusable Structured Audit Record Schema (JSON)

```json
{
  "vendor_placeholder": "Vendor Alpha",
  "audit_date_utc": "2026-01-15T00:00:00Z",
  "target_jurisdiction": "Region-AP-1",
  "layers": {
    "L1_storage_residency": {
      "status": "verified",
      "source_url": "https://vendor-alpha.example/legal/dpa",
      "http_status": 200,
      "section_ref": "DPA Section 4.1",
      "verbatim_quote": "Customer primary databases and encrypted backups are hosted exclusively within Region-AP-1."
    },
    "L2_ai_inference_residency": {
      "status": "verified",
      "source_url": "https://vendor-alpha.example/legal/ai-addendum",
      "http_status": 200,
      "section_ref": "AI Addendum Section 2.3",
      "verbatim_quote": "All inference and transcription payloads are processed exclusively on single-region endpoints in Region-AP-1."
    },
    "L3_subprocessors": {
      "status": "verified",
      "subprocessor_count": 4,
      "cross_border_ai_subprocessors": []
    },
    "L4_training_opt_out_and_zdr": {
      "status": "verified",
      "model_training_opt_out": true,
      "upstream_zdr_confirmed": true
    },
    "L5_cross_region_routing": {
      "status": "verified",
      "global_inference_profile_used": false,
      "failover_stays_in_region": true
    }
  },
  "reviewer_signoff": {
    "pass_1_scout_completed": true,
    "pass_2_skeptical_review_completed": true,
    "all_urls_live": true,
    "grade": "Tier A"
  }
}
```
