"""Build SHA-256-locked natural-language Qwen3-8B workloads with strict Train/Val/Test FinQA splits."""
import gzip
import hashlib
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA_FILE = ROOT / "datasets/peer/v20240704/FinQA.jsonl"
MODEL_DIR = ROOT / "models/Qwen3-8B"
WORKLOAD_DIR = HERE / "workloads"

DOMAINS = ("Valuation", "Credit", "Accounting", "Macro")
SHARED_STAGES = {
    1: "SharedNormalizer",
    3: "SharedQuantAuditor",
    5: "SharedRiskGate",
    7: "SharedCompliance",
    9: "SharedSignoff",
}

PEER_TEAMS = (
    "EquityValuation",
    "FixedIncomeCredit",
    "SemiconductorCycle",
    "BankingLiquidity",
    "ConsumerRetail",
    "HealthcarePharma",
    "IndustrialSupply",
    "EnergyTransition",
    "MacroPolicyFX",
    "TechCloudSaaS",
    "RealEstateREIT",
    "AssetAllocation",
)
PEER_ROLES = ("planning", "executing", "expressing", "reviewing")

STAGE_DIRECTIVES = {
    0: "Perform initial domain decomposition, extract core financial metrics, and state key drivers.",
    1: "Normalize units, currencies, fiscal calendars, and baseline denominators across inputs.",
    2: "Model primary quantitative sensitivities, margin drivers, and valuation or credit bounds.",
    3: "Audit all arithmetic ratios, growth decompositions, and potential accounting distortions.",
    4: "Benchmark company positioning against peer multiples, capital structure, and competitive moat.",
    5: "Evaluate downside stress scenarios, covenant headroom, and tail-risk transmission channels.",
    6: "Synthesize medium-term catalysts, capital allocation trade-offs, and earnings quality.",
    7: "Verify alignment with IFRS/GAAP disclosure rules, governance checks, and analytical caveats.",
    8: "Formulate a domain-specific analytical conclusion with explicit numerical ranges and triggers.",
    9: "Deliver the final executive investment committee sign-off summary and action recommendation.",
}

DOMAIN_CLAUSES = {
    "Valuation": [
        "Discounted cash flow models must reconcile unlevered free cash flow from EBIT*(1-t) plus D&A minus CapEx and change in net working capital.",
        "Terminal value calculations should cross-check perpetual Gordon growth against conservative exit EV/EBITDA multiples anchored to cycle medians.",
        "Enterprise value bridges must incorporate minority interest, preferred equity, lease liabilities under IFRS 16, and restricted cash adjustments.",
        "WACC estimation requires market-value capital weights, unlevered sector beta re-levered for target debt-to-equity, and after-tax marginal borrowing cost.",
        "Forward P/E multiples must adjust for non-recurring restructuring charges, stock-based compensation dilution, and pension interest anomalies.",
        "ROIC decomposition separates NOPAT margin from invested capital turnover to distinguish pricing power from capital intensity.",
        "Sum-of-the-parts valuation applies distinct peer EV/Sales or EV/EBIT multiples to high-growth software vs mature hardware segments.",
        "Cyclical industries require mid-cycle normalized earnings rather than peak-margin multiples to prevent valuation traps.",
        "Buyback yield plus dividend yield forms total shareholder yield, which must be evaluated against free cash flow conversion ratios.",
        "Option-adjusted equity value and convertible bond dilution must be modeled using the treasury stock and if-converted methods.",
        "Revenue quality checks compare billings growth and deferred revenue waterfalls against recognized top-line acceleration.",
        "Margin expansion forecasts must specify gross-margin mix shifts versus operating-leverage SG&A absorption.",
        "CapEx-to-depreciation ratios above 1.4x signal capacity expansion phases requiring explicit working-capital reinvestment modeling.",
        "Customer acquisition cost payback and net dollar retention govern terminal SaaS cohort economics under rising discount rates.",
        "Implied ERP sensitivity tables should bracket +/- 50 bps in WACC and +/- 25 bps in terminal growth.",
        "Price-to-tangible-book valuation applies to capital-heavy financials when adjusted for unrealized AFS securities losses.",
    ],
    "Credit": [
        "Leverage diagnostics track gross debt/EBITDA, net debt/EBITDA, and lease-adjusted total debt/EBITDAR across trailing twelve months.",
        "Interest coverage ratios compare EBITDA and (EBITDA - CapEx) against cash interest expense to test debt-service resilience.",
        "Liquidity waterfalls evaluate unrestricted cash, undrawn revolving credit facilities, and near-term debt maturity walls over 24 months.",
        "Senior secured recovery models test asset coverage under distressed liquidation haircuts for inventory, receivables, and PP&E.",
        "Maintenance covenants typically cap net leverage at 3.5x-4.5x and require minimum fixed-charge coverage of 1.25x.",
        "Springing lien and restricted-payment baskets govern dividend leakage risk to subordinated or equity holders.",
        "Floating-rate debt exposure must be stress-tested for +200 bps SOFR shifts net of interest-rate swap hedges.",
        "Supplier finance and reverse factoring arrangements require reclassification when payment terms exceed standard trade norms.",
        "Working capital seasonality can create intra-quarter revolver draw spikes hidden by year-end balance-sheet snapshots.",
        "Refinancing spreads widen nonlinearly when issuer credit ratings cross the BB+/Ba1 fallen-angel threshold.",
        "Contingent liabilities, environmental remediation reserves, and multi-employer pension deficits represent debt-like claims.",
        "Free cash flow before dividends minus mandatory amortization defines organic deleveraging capacity per annum.",
        "Credit default swap basis and option-adjusted spread curves reflect market-implied default hazard rates.",
        "Securitized receivables conduits with recourse clauses must be consolidated into adjusted leverage metrics.",
        "Counterparty concentration exceeding 15% of revenue elevates cash-conversion disruption risk under credit tightening.",
        "Priority of claims across holdco vs opco notes determines structural subordination haircuts in restructuring.",
    ],
    "Accounting": [
        "ASC 606 / IFRS 15 revenue recognition requires verifying performance obligations, variable consideration constraints, and principal-vs-agent status.",
        "Channel stuffing indicators include days sales outstanding rising faster than revenue alongside shrinking allowance for doubtful accounts.",
        "Inventory obsolescence checks compare DIO trends against gross-margin compression and LIFO reserve liquidations.",
        "Capitalized software development costs under ASC 350-40 inflate operating cash flow relative to expensed R&D peers.",
        "Operating vs finance lease classification under ASC 842 alters EBITDA comparability unless rent expense is tracked consistently.",
        "Effective tax rate bridges must separate statutory rate, R&D tax credits, foreign income mix, and one-time valuation allowance releases.",
        "Goodwill impairment triggers under ASC 350 arise when reporting-unit fair value trails carrying value due to sustained multiple compression.",
        "Non-GAAP adjusted EBITDA exclusions must be scrutinized for recurring cash severance, legal settlements, and facility exit costs.",
        "Accruals quality metrics (Sloan ratio) compare net income minus operating cash flow scaled by average total assets.",
        "Related-party transactions and off-balance-sheet joint ventures require footnote reconciliation of transfer pricing and guarantees.",
        "Warranty reserve adequacy compares accrual additions as a percentage of product revenue against actual claims paid.",
        "Pension accounting separates service cost in operating income from expected return assumptions in non-operating lines.",
        "Foreign currency translation adjustments in OCI diverge from transaction gains/losses recognized in net income.",
        "Restructuring reserve reversals can artificially boost quarterly operating margins without underlying demand recovery.",
        "Deferred tax liabilities from accelerated depreciation represent interest-free government financing while CapEx grows.",
        "Share count reconciliation must verify weighted-average diluted shares against period-end basic plus unvested RSUs.",
    ],
    "Macro": [
        "Purchasing Managers Index readings above 50 indicate manufacturing expansion, while new-orders minus inventories forecasts turning points.",
        "Real yield shifts on 10-year sovereign bonds drive equity duration repricing across long-duration growth equities.",
        "Yield-curve inversions (10Y-2Y and 10Y-3M) historically lead credit tightening cycles and industrial CapEx slowdowns by 4-6 quarters.",
        "Central bank policy rates transmit to corporate borrowers with a 3-5 quarter lag as fixed-rate debt rolls into higher coupons.",
        "Cross-border FX translation sensitivity compares local-currency organic revenue growth against USD-reported constant-currency deltas.",
        "Commodity input pass-through lags determine gross-margin compression during energy, copper, and wafer-substrate price spikes.",
        "Fiscal deficit expansion and sovereign bond issuance schedules influence term premia and bank deposit competition.",
        "Household excess savings depletion and credit-card delinquency trends anchor discretionary consumer demand forecasts.",
        "Semiconductor inventory cycles track foundry utilization, DRAM contract pricing, and hyperscaler AI CapEx budgets.",
        "Export control regimes and tariff schedules reshape regional supply-chain CapEx and working-capital buffer requirements.",
        "Labor market tightness measured by unit labor costs and quit rates governs services inflation persistence.",
        "Cross-border capital flows respond to real rate differentials, sovereign risk premia, and hedging costs.",
        "Banking sector net interest margins compress when deposit betas accelerate faster than loan-book repricing.",
        "Industrial capacity utilization above 80% signals pricing-power inflection and capital-goods order backlog growth.",
        "Housing starts and mortgage-rate spreads lead durable goods, appliances, and building-materials shipments.",
        "Credit impulse measured as new net credit creation over GDP drives cyclical recovery velocity across emerging and developed markets.",
    ],
}

SHARED_CLAUSES = {
    "SharedNormalizer": [
        "All monetary figures must be standardized to millions of reporting currency with explicit conversion rates documented.",
        "Fiscal year-end mismatches (calendar Dec-31 vs Jan-31 or Mar-31) require LTM interpolation before peer comparison.",
        "Percentage margins and basis-point changes must distinguish sequential QoQ momentum from YoY seasonality.",
        "Share-split adjustments and ADS-to-ordinary share ratios must be normalized across historical per-share series.",
        "Pro-forma M&A adjustments require aligning pre-acquisition baseline periods to eliminate inorganic growth distortions.",
    ],
    "SharedQuantAuditor": [
        "Verify that every ratio numerator and denominator uses matched stock-vs-flow timing (e.g., average assets for ROA).",
        "Cross-check margin arithmetic so Gross Margin minus OpEx/Sales reconciles cleanly to GAAP Operating Margin.",
        "Flag survivorship or sample-selection bias when comparing current winners against historical sector averages.",
        "Confirm units on basis points, percentage points, and compound annual growth rates (CAGR) across multi-year spans.",
        "Validate sensitivity monotonicity so higher discount rates strictly lower DCF present values.",
    ],
    "SharedRiskGate": [
        "Test single-factor concentration risks including top-3 customers, single-source suppliers, and geographic revenue exposure.",
        "Require explicit downside scenarios modeling -15% revenue shock and +150 bps cost of capital simultaneously.",
        "Flag liquidity cliffs where short-term debt plus committed CapEx exceeds cash plus operating cash flow.",
        "Check correlation breakdown under market stress where defensive and cyclical exposures co-move negatively.",
        "Ensure regulatory, antitrust, and environmental compliance exposures carry quantified probability-weighted ranges.",
    ],
    "SharedCompliance": [
        "Confirm distinction between historical audited disclosures, management guidance, and analyst estimates.",
        "Verify alignment with IFRS/GAAP terminology without conflating operating lease ROU assets with owned PP&E.",
        "Document material off-balance-sheet commitments, litigation contingencies, and subsequent events.",
        "Ensure forward-looking statements cite explicit operational assumptions and falsifiable milestones.",
        "Check that peer-group definitions reflect comparable business models, scale, and accounting regimes.",
    ],
    "SharedSignoff": [
        "Synthesize Valuation, Credit, Accounting, and Macro pillars into a balanced risk-reward thesis.",
        "State primary upside catalysts, primary downside invalidation triggers, and key monitoring KPIs.",
        "Reconcile conflicting signals between short-term cyclical headwinds and structural multi-year compounding.",
        "Assign explicit confidence bounds grounded in balance-sheet resilience and cash-flow visibility.",
        "Present a crisp, auditable investment committee summary free of vague qualitative filler.",
    ],
}

PEER_ROLE_CLAUSES = {
    "planning": [
        "Decompose the financial inquiry into verifiable sub-questions, data requirements, and analytical sequence.",
        "Identify required historical statements, peer benchmarks, macro indicators, and accounting footnotes.",
        "Establish scope boundaries, key assumptions to test, and potential confounding variables.",
    ],
    "executing": [
        "Execute quantitative extraction, ratio computation, variance attribution, and cross-period comparison.",
        "Compute margin bridges, leverage ratios, cash-conversion metrics, and sensitivity bounds cleanly.",
        "Cross-check intermediate figures for internal arithmetic consistency and unit alignment.",
    ],
    "expressing": [
        "Translate quantitative findings into clear, structured financial prose citing exact metrics and drivers.",
        "Highlight key trade-offs, causal mechanisms, and industry context without unnecessary repetition.",
        "Organize conclusions logically from primary headline takeaway to supporting evidence and caveats.",
    ],
    "reviewing": [
        "Audit logical coherence, factual grounding, numerical precision, and completeness against the original query.",
        "Verify that risks, limitations, and alternative interpretations are transparently addressed.",
        "Deliver a crisp final verification statement confirming analytical rigor and decision readiness.",
    ],
}

# Coherent filler vocabulary of varied analytical terms for exact BPE length calibration
FILLER_WORDS = [
    "revenue", "margin", "capital", "liquidity", "solvency", "cashflow", "earnings",
    "valuation", "leverage", "coverage", "guidance", "backlog", "inventory", "receivables",
    "payables", "turnover", "multiple", "discount", "spread", "duration", "catalyst",
    "headwind", "tailwind", "outlook", "benchmark", "audit", "covenant", "exposure",
    "sensitivity", "resilience", "efficiency", "allocation", "discipline", "visibility",
    "stability", "quality", "growth", "yield", "return", "risk", "equity", "credit",
    "market", "sector", "cycle", "policy", "demand", "supply", "pricing", "cost",
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_ids(ids: list[int]) -> str:
    return sha256_bytes(json.dumps(ids).encode("utf-8"))


def build_coherent_handbook(
    tok,
    role_name: str,
    stage_idx: int,
    domain_name: str,
    clauses: list[str],
    target_tokens: int,
    seed: int,
) -> tuple[str, list[int]]:
    """Build a coherent domain handbook whose chat system+user-header prefix is exact target_tokens."""
    rng = random.Random(seed)
    header = (
        f"Role Charter: {role_name} | Stage {stage_idx} | Focus: {domain_name}.\n"
        f"Mandate: Apply rigorous quantitative financial analysis using the standards below.\n\n"
    )
    sections = []
    idx = 1
    # Generate distinct analytical sections combining domain clauses & structured contexts
    rotated = list(clauses)
    rng.shuffle(rotated)
    aspect_tags = [
        "Core Principle", "Measurement Rule", "Stress Protocol", "Cross-Check",
        "Disclosure Standard", "Peer Calibration", "Risk Boundary", "Reporting Format",
        "Sensitivity Rule", "Capital Discipline", "Quality Screen", "Cycle Adjustment",
    ]
    focus_items = [
        "operating cash conversion", "net debt trajectory", "gross margin stability",
        "working capital velocity", "return on invested capital", "interest coverage headroom",
        "deferred revenue momentum", "free cash flow yield", "balance sheet durability",
        "pricing power retention", "capital expenditure intensity", "tax rate normalization",
        "lease liability adjustments", "contingent reserve adequacy", "FX translation impact",
        "credit spread sensitivity", "customer concentration limits", "inventory obsolescence",
    ]

    while True:
        c1 = rotated[(idx - 1) % len(rotated)]
        c2 = rotated[(idx + 3) % len(rotated)]
        tag = aspect_tags[(idx + seed) % len(aspect_tags)]
        foc = focus_items[(idx * 5 + seed) % len(focus_items)]
        sec = (
            f"[{role_name} Guideline {idx:03d} - {tag} on {foc}]\n"
            f"1) {c1}\n"
            f"2) Prioritize {foc} when reconciling {domain_name} assumptions: {c2}\n\n"
        )
        candidate_body = header + "".join(sections) + sec
        candidate_text = f"<|im_start|>system\n{candidate_body}<|im_end|>\n<|im_start|>user\n"
        cur_len = len(tok.encode(candidate_text, add_special_tokens=False))
        if cur_len > target_tokens - 24:
            break
        sections.append(sec)
        idx += 1

    # Add a clean closing checklist line calibrated to exact target_tokens
    base_body = header + "".join(sections)
    prefix_no_close = f"<|im_start|>system\n{base_body}Checklist keywords:"
    close_suffix = ".<|im_end|>\n<|im_start|>user\n"

    # Grow keyword list until near target_tokens, then fine-tune single tokens
    words = []
    step = 0
    while True:
        w = FILLER_WORDS[(seed * 7 + step * 3) % len(FILLER_WORDS)]
        trial_words = words + [w]
        trial_text = f"{prefix_no_close} {', '.join(trial_words)}{close_suffix}"
        n_tok = len(tok.encode(trial_text, add_special_tokens=False))
        if n_tok > target_tokens:
            break
        words = trial_words
        step += 1
        if n_tok == target_tokens:
            ids = tok.encode(trial_text, add_special_tokens=False)
            return f"{base_body}Checklist keywords: {', '.join(words)}.", ids

    # Fine-tune exact remaining delta (1..3 tokens)
    cur_text = f"{prefix_no_close} {', '.join(words)}{close_suffix}"
    cur_len = len(tok.encode(cur_text, add_special_tokens=False))
    if cur_len < target_tokens:
        # Try single-token English words appended with a space
        for cand_w in FILLER_WORDS + ["and", "in", "on", "for", "by", "to", "of", "at", "as", "or"]:
            for suffix_extra in [f" {cand_w}", f", {cand_w}"]:
                trial_words_str = (", ".join(words) + suffix_extra) if words else cand_w
                trial_text = f"{prefix_no_close} {trial_words_str}{close_suffix}"
                n_tok = len(tok.encode(trial_text, add_special_tokens=False))
                if n_tok == target_tokens:
                    ids = tok.encode(trial_text, add_special_tokens=False)
                    return f"{base_body}Checklist keywords: {trial_words_str}.", ids
        # Multi-step exact greedy adjustment
        cur_str = ", ".join(words)
        while len(tok.encode(f"{prefix_no_close} {cur_str}{close_suffix}", add_special_tokens=False)) < target_tokens:
            cur_n = len(tok.encode(f"{prefix_no_close} {cur_str}{close_suffix}", add_special_tokens=False))
            added = False
            for cand_w in ["of", "and", "to", "in", "risk", "cost", "yield", "flow", "rate", "debt"]:
                cand_str = f"{cur_str} {cand_w}" if cur_str else cand_w
                nxt_n = len(tok.encode(f"{prefix_no_close} {cand_str}{close_suffix}", add_special_tokens=False))
                if cur_n < nxt_n <= target_tokens:
                    cur_str = cand_str
                    added = True
                    break
            if not added:
                raise RuntimeError(f"Could not hit exact token length {target_tokens} for {role_name}")
        final_text = f"{prefix_no_close} {cur_str}{close_suffix}"
        ids = tok.encode(final_text, add_special_tokens=False)
        assert len(ids) == target_tokens
        return f"{base_body}Checklist keywords: {cur_str}.", ids

    final_text = cur_text
    ids = tok.encode(final_text, add_special_tokens=False)
    assert len(ids) == target_tokens
    return f"{base_body}Checklist keywords: {', '.join(words)}.", ids


def render_prompt(tok, system_content: str, expected_prefix_ids: list[int], user_content: str) -> tuple[str, list[int]]:
    text = tok.apply_chat_template(
        [{"role": "system", "content": system_content}, {"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(text, add_special_tokens=False)
    assert ids[: len(expected_prefix_ids)] == expected_prefix_ids, (
        f"Prefix mismatch! Expected {len(expected_prefix_ids)} prefix tokens to match exactly."
    )
    return text, ids


def build_b4_suite(tok, split_questions: dict, fixed_len: int, max_new_tokens: int, suite_name: str):
    agents = {}
    agent_sys = {}
    stages = []
    seed_base = 1000 if fixed_len == 8192 else 2000
    for s in range(10):
        if s % 2 == 0:
            stage_roles = []
            for d_idx, dom in enumerate(DOMAINS):
                role = f"s{s}_{dom}"
                stage_roles.append(role)
                clauses = DOMAIN_CLAUSES[dom] + DOMAIN_CLAUSES[DOMAINS[(d_idx + 1) % 4]][:4]
                sys_txt, p_ids = build_coherent_handbook(
                    tok, role, s, dom, clauses, fixed_len, seed_base + s * 10 + d_idx
                )
                agents[role] = p_ids
                agent_sys[role] = sys_txt
            stages.append(stage_roles)
        else:
            role = f"s{s}_{SHARED_STAGES[s]}"
            clauses = SHARED_CLAUSES[SHARED_STAGES[s]] + DOMAIN_CLAUSES[DOMAINS[s % 4]]
            sys_txt, p_ids = build_coherent_handbook(
                tok, role, s, SHARED_STAGES[s], clauses, fixed_len, seed_base + s * 10 + 9
            )
            agents[role] = p_ids
            agent_sys[role] = sys_txt
            stages.append([role])

    assert len(agents) == 25
    # Verify distinct prefixes (low max common prefix across different agents)
    sorted_p = sorted(agents.values())
    max_lcp = max(
        next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), len(x))
        for x, y in zip(sorted_p, sorted_p[1:])
    )
    assert max_lcp <= 16, f"Expected distinct agent prefixes, got max_lcp={max_lcp}"

    def make_runs(q_rows, num_rounds: int, rng_seed: int):
        rng = random.Random(rng_seed)
        runs = []
        for r in range(num_rounds):
            q_idx, q_text = q_rows[r % len(q_rows)]
            dom_idx = rng.randrange(4)
            steps = []
            for s in range(10):
                if s % 2 == 0:
                    if s > 0 and rng.random() >= 0.92:
                        choices = [d for d in range(4) if d != dom_idx]
                        dom_idx = rng.choice(choices)
                    role = f"s{s}_{DOMAINS[dom_idx]}"
                    domain_label = DOMAINS[dom_idx]
                else:
                    role = f"s{s}_{SHARED_STAGES[s]}"
                    domain_label = SHARED_STAGES[s]
                user_msg = (
                    f"[Workflow Round {r+1} | Stage {s} | {domain_label} | FinQA#{q_idx}]\n"
                    f"Question: {q_text}\n"
                    f"Directive: {STAGE_DIRECTIVES[s]}\n"
                    f"Respond concisely in clear analytical English with specific metrics and rationale."
                )
                full_text, full_ids = render_prompt(tok, agent_sys[role], agents[role], user_msg)
                suffix = full_ids[fixed_len:]
                assert len(suffix) <= 256, f"Dynamic suffix too long: {len(suffix)}"
                steps.append({
                    "stage": s,
                    "agent": role,
                    "finqa_idx": q_idx,
                    "question": q_text,
                    "user_prompt": user_msg,
                    "suffix": suffix,
                    "prompt_sha256": sha256_ids(full_ids),
                })
            runs.append(steps)
        return runs

    splits = {
        "train": make_runs(split_questions["train"], 30, seed_base + 11),
        "val": make_runs(split_questions["val"], 15, seed_base + 22),
        "test": make_runs(split_questions["test"], 10, seed_base + 33),
    }

    payload = {
        "profile": suite_name,
        "model": "Qwen3-8B",
        "enable_thinking": False,
        "fixed_tokens": fixed_len,
        "max_new_tokens": max_new_tokens,
        "context": fixed_len + 256 + max_new_tokens,
        "branches": 4,
        "domain_persistence": 0.92,
        "max_common_prefix_tokens": max_lcp,
        "stages": stages,
        "agents": agents,
        "agent_system_prompts": agent_sys,
        "splits": splits,
        "split_indices": {
            "train": [q[0] for q in split_questions["train"]],
            "val": [q[0] for q in split_questions["val"]],
            "test": [q[0] for q in split_questions["test"]],
        },
    }
    return payload


def build_peer_c32_suite(tok, split_questions: dict):
    fixed_len = 1536
    max_new_tokens = 48
    agents = {}
    agent_sys = {}
    for t_idx, team in enumerate(PEER_TEAMS):
        dom = DOMAINS[t_idx % 4]
        for r_idx, role in enumerate(PEER_ROLES):
            agent_id = f"team{t_idx:02d}_{team}_{role}"
            clauses = PEER_ROLE_CLAUSES[role] + DOMAIN_CLAUSES[dom] + SHARED_CLAUSES[SHARED_STAGES[1 + 2 * (r_idx % 4)]]
            sys_txt, p_ids = build_coherent_handbook(
                tok, agent_id, r_idx, f"{team}/{role}", clauses, fixed_len, 3000 + t_idx * 10 + r_idx
            )
            agents[agent_id] = p_ids
            agent_sys[agent_id] = sys_txt

    assert len(agents) == 48
    sorted_p = sorted(agents.values())
    max_lcp = max(
        next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), len(x))
        for x, y in zip(sorted_p, sorted_p[1:])
    )
    assert max_lcp <= 16, f"Expected distinct PEER agent prefixes, got max_lcp={max_lcp}"

    def make_cohort(q_rows, num_workflows: int, prefix_tag: str):
        workflows = []
        for w in range(num_workflows):
            t_idx = w % len(PEER_TEAMS)
            team = PEER_TEAMS[t_idx]
            q_idx, q_text = q_rows[w % len(q_rows)]
            steps = []
            for r_idx, role in enumerate(PEER_ROLES):
                agent_id = f"team{t_idx:02d}_{team}_{role}"
                user_msg = (
                    f"[PEER {prefix_tag} Workflow {w+1:02d} | Team {team} | Role {role} | FinQA#{q_idx}]\n"
                    f"Question: {q_text}\n"
                    f"Task: Execute the {role} phase for {team} concisely with grounded metrics."
                )
                full_text, full_ids = render_prompt(tok, agent_sys[agent_id], agents[agent_id], user_msg)
                suffix = full_ids[fixed_len:]
                assert len(suffix) <= 256
                steps.append({
                    "stage": r_idx,
                    "role": role,
                    "agent": agent_id,
                    "finqa_idx": q_idx,
                    "question": q_text,
                    "user_prompt": user_msg,
                    "suffix": suffix,
                    "prompt_sha256": sha256_ids(full_ids),
                })
            workflows.append({"workflow_id": f"{prefix_tag}-w{w:02d}", "team": team, "steps": steps})
        return workflows

    payload = {
        "profile": "nat-peer-qwen3-c32",
        "model": "Qwen3-8B",
        "enable_thinking": False,
        "fixed_tokens": fixed_len,
        "max_new_tokens": max_new_tokens,
        "context": fixed_len + 256 + max_new_tokens,
        "admission": 16,
        "gpu_slots": 24576,
        "host_gb": 20,
        "teams": list(PEER_TEAMS),
        "roles": list(PEER_ROLES),
        "max_common_prefix_tokens": max_lcp,
        "agents": agents,
        "agent_system_prompts": agent_sys,
        "splits": {
            "train": make_cohort(split_questions["train"], 24, "train"),
            "val": make_cohort(split_questions["val"], 12, "val"),
            "test": make_cohort(split_questions["test"], 32, "test"),
        },
        "split_indices": {
            "train": [q[0] for q in split_questions["train"]],
            "val": [q[0] for q in split_questions["val"]],
            "test": [q[0] for q in split_questions["test"]],
        },
    }
    return payload


def write_locked_gz(path: Path, obj: dict) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    # Use deterministic gzip header (mtime=0) so sha256 is reproducible
    buf = gzip.compress(raw, mtime=0)
    path.write_bytes(buf)
    return sha256_bytes(buf)


def main():
    WORKLOAD_DIR.mkdir(parents=True, exist_ok=True)
    lines = DATA_FILE.read_bytes().splitlines()
    assert len(lines) == 100
    questions = [json.loads(line)["text"] for line in lines]
    assert len(set(questions)) == 100

    split_questions = {
        "train": [(i, questions[i]) for i in range(0, 30)],
        "val": [(i, questions[i]) for i in range(30, 45)],
        "test": [(i, questions[i]) for i in range(45, 100)],
    }
    train_set = {q for _, q in split_questions["train"]}
    val_set = {q for _, q in split_questions["val"]}
    test_set = {q for _, q in split_questions["test"]}
    assert not (train_set & val_set)
    assert not (train_set & test_set)
    assert not (val_set & test_set)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

    suites = [
        ("nat-qwen3-b4-8192-12", build_b4_suite(tok, split_questions, 8192, 12, "nat-qwen3-b4-8192-12")),
        ("nat-qwen3-b4-8192-32", build_b4_suite(tok, split_questions, 8192, 32, "nat-qwen3-b4-8192-32")),
        ("nat-qwen3-b4-4096-64", build_b4_suite(tok, split_questions, 4096, 64, "nat-qwen3-b4-4096-64")),
        ("nat-peer-qwen3-c32", build_peer_c32_suite(tok, split_questions)),
    ]

    manifest = {
        "finqa_sha256": sha256_bytes(DATA_FILE.read_bytes()),
        "tokenizer_sha256": sha256_bytes((MODEL_DIR / "tokenizer.json").read_bytes()),
        "split_indices": {"train": "0..29", "val": "30..44", "test": "45..99"},
        "suites": {},
    }
    for name, payload in suites:
        # Also save train+val separately from test so train_and_select.py can assert test_files_read=False!
        test_payload = dict(payload)
        trainval_payload = {k: v for k, v in payload.items() if k != "splits"}
        trainval_payload["splits"] = {
            "train": payload["splits"]["train"],
            "val": payload["splits"]["val"],
        }
        tv_path = WORKLOAD_DIR / f"{name}.trainval.json.gz"
        test_path = WORKLOAD_DIR / f"{name}.full.json.gz"
        tv_sha = write_locked_gz(tv_path, trainval_payload)
        full_sha = write_locked_gz(test_path, test_payload)
        manifest["suites"][name] = {
            "trainval_file": tv_path.name,
            "trainval_sha256": tv_sha,
            "full_file": test_path.name,
            "full_sha256": full_sha,
            "fixed_tokens": payload["fixed_tokens"],
            "max_new_tokens": payload["max_new_tokens"],
            "context": payload["context"],
            "agents": len(payload["agents"]),
            "max_common_prefix_tokens": payload["max_common_prefix_tokens"],
        }
        print(f"Built {name}: agents={len(payload['agents'])}, fixed={payload['fixed_tokens']}, max_lcp={payload['max_common_prefix_tokens']}, tv_sha={tv_sha[:12]}, full_sha={full_sha[:12]}")

    (WORKLOAD_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Saved manifest:", WORKLOAD_DIR / "manifest.json")


if __name__ == "__main__":
    main()
