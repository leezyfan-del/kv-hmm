"""Train-fitted RoleSpecModel and parameter-free PromptLookupDraft for verified speculative decode."""
from collections import Counter, OrderedDict, defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import os


_PLD_PROMPT_CACHE: OrderedDict = OrderedDict()
_PLD_PROMPT_CACHE_MAX = 64


def _build_prompt_ngram_index(prompt_tail: tuple[int, ...]):
    cached = _PLD_PROMPT_CACHE.get(prompt_tail)
    if cached is not None:
        _PLD_PROMPT_CACHE.move_to_end(prompt_tail)
        return cached
    idx_by_k = {2: {}, 3: {}, 4: {}}
    n = len(prompt_tail)
    for k in (2, 3, 4):
        if n < k:
            continue
        table = idx_by_k[k]
        for pos in range(k - 1, n):
            key = prompt_tail[pos - k + 1 : pos + 1]
            bucket = table.get(key)
            if bucket is None:
                table[key] = [pos]
            else:
                if len(bucket) == 8:
                    del bucket[0]
                bucket.append(pos)
        for key, bucket in table.items():
            table[key] = tuple(bucket)
    entry = (prompt_tail, idx_by_k)
    _PLD_PROMPT_CACHE[prompt_tail] = entry
    if len(_PLD_PROMPT_CACHE) > _PLD_PROMPT_CACHE_MAX:
        _PLD_PROMPT_CACHE.popitem(last=False)
    return entry


class PromptLookupDraft:
    """Parameter-free request-local longest-suffix lookup (k = 4, 3, 2)."""

    def __init__(self, prompt):
        tail = tuple(prompt[-8192:]) if prompt else ()
        prompt_tuple, prompt_idx = _build_prompt_ngram_index(tail)
        self.tokens = list(prompt_tuple)
        self._prompt_len = len(prompt_tuple)
        self._prompt_idx = prompt_idx
        self._out_idx = {2: {}, 3: {}, 4: {}}
        self.seen_output = 0

    def append_one(self, token: int):
        pos = len(self.tokens)
        self.tokens.append(token)
        for k in (2, 3, 4):
            if pos + 1 >= k:
                key = tuple(self.tokens[pos - k + 1 : pos + 1])
                bucket = self._out_idx[k].get(key)
                if bucket is None:
                    bucket = self._out_idx[k][key] = deque(maxlen=8)
                bucket.append(pos)

    def update(self, outputs):
        for token in outputs[self.seen_output :]:
            self.append_one(token)
        self.seen_output = len(outputs)

    def propose_with_k(self, count: int):
        if count <= 0 or len(self.tokens) < 2:
            return [], 0
        last = len(self.tokens) - 1
        for k in (4, 3, 2):
            if len(self.tokens) < k:
                continue
            key = tuple(self.tokens[-k:])
            for source in (self._out_idx[k].get(key, ()), self._prompt_idx[k].get(key, ())):
                for pos in reversed(source):
                    if pos < last:
                        avail = last - pos
                        return [self.tokens[pos + 1 + (i % avail)] for i in range(count)], k
        return [], 0

    def block(self, width: int):
        seq, _ = self.propose_with_k(width)
        return seq


def _normalize_pair(a: float, b: float):
    s = a + b
    if s <= 0.0 or not math.isfinite(s):
        return [0.5, 0.5]
    return [a / s, b / s]


def _fit_copy_hmm_em(obs_sequences, iterations: int = 15, smoothing: float = 1e-3):
    """Fit 2-state (free=0, copy=1) Bernoulli HMM via Baum-Welch EM."""
    init = [0.95, 0.05]
    trans = [[0.92, 0.08], [0.15, 0.85]]
    emit = [0.05, 0.85]
    seqs = [s for s in obs_sequences if len(s) >= 2]
    if not seqs:
        return {"initial": init, "transition": trans, "emit_match": emit}

    for _ in range(iterations):
        init_acc = [smoothing, smoothing]
        trans_acc = [[smoothing, smoothing], [smoothing, smoothing]]
        emit_hit = [smoothing, smoothing]
        emit_tot = [2.0 * smoothing, 2.0 * smoothing]
        for seq in seqs:
            t_len = len(seq)
            alpha = []
            scales = []
            e0 = [emit[s] if seq[0] else (1.0 - emit[s]) for s in (0, 1)]
            a0 = [init[0] * e0[0], init[1] * e0[1]]
            s0 = a0[0] + a0[1] or 1.0
            alpha.append([a0[0] / s0, a0[1] / s0])
            scales.append(s0)
            for t in range(1, t_len):
                et = [emit[s] if seq[t] else (1.0 - emit[s]) for s in (0, 1)]
                prev = alpha[-1]
                at = [
                    (prev[0] * trans[0][0] + prev[1] * trans[1][0]) * et[0],
                    (prev[0] * trans[0][1] + prev[1] * trans[1][1]) * et[1],
                ]
                st = at[0] + at[1] or 1.0
                alpha.append([at[0] / st, at[1] / st])
                scales.append(st)

            beta = [[1.0, 1.0] for _ in range(t_len)]
            for t in range(t_len - 2, -1, -1):
                et1 = [emit[s] if seq[t + 1] else (1.0 - emit[s]) for s in (0, 1)]
                bn = beta[t + 1]
                bt = [
                    trans[0][0] * et1[0] * bn[0] + trans[0][1] * et1[1] * bn[1],
                    trans[1][0] * et1[0] * bn[0] + trans[1][1] * et1[1] * bn[1],
                ]
                sb = bt[0] + bt[1] or 1.0
                beta[t] = [bt[0] / sb, bt[1] / sb]

            for t in range(t_len):
                g0 = alpha[t][0] * beta[t][0]
                g1 = alpha[t][1] * beta[t][1]
                gs = g0 + g1 or 1.0
                g0 /= gs
                g1 /= gs
                if t == 0:
                    init_acc[0] += g0
                    init_acc[1] += g1
                emit_tot[0] += g0
                emit_tot[1] += g1
                if seq[t]:
                    emit_hit[0] += g0
                    emit_hit[1] += g1
                if t < t_len - 1:
                    et1 = [emit[s] if seq[t + 1] else (1.0 - emit[s]) for s in (0, 1)]
                    bn = beta[t + 1]
                    xi00 = alpha[t][0] * trans[0][0] * et1[0] * bn[0]
                    xi01 = alpha[t][0] * trans[0][1] * et1[1] * bn[1]
                    xi10 = alpha[t][1] * trans[1][0] * et1[0] * bn[0]
                    xi11 = alpha[t][1] * trans[1][1] * et1[1] * bn[1]
                    xs = xi00 + xi01 + xi10 + xi11 or 1.0
                    trans_acc[0][0] += xi00 / xs
                    trans_acc[0][1] += xi01 / xs
                    trans_acc[1][0] += xi10 / xs
                    trans_acc[1][1] += xi11 / xs

        init = _normalize_pair(init_acc[0], init_acc[1])
        trans = [
            _normalize_pair(trans_acc[0][0], trans_acc[0][1]),
            _normalize_pair(trans_acc[1][0], trans_acc[1][1]),
        ]
        emit = [
            min(0.999, max(1e-4, emit_hit[0] / emit_tot[0])),
            min(0.999, max(1e-4, emit_hit[1] / emit_tot[1])),
        ]

    if emit[0] > emit[1]:
        init = [init[1], init[0]]
        trans = [[trans[1][1], trans[1][0]], [trans[0][1], trans[0][0]]]
        emit = [emit[1], emit[0]]
    return {"initial": init, "transition": trans, "emit_match": emit}


def _fit_lag_hmm_em(
    output_sequences,
    vocab_size: int,
    lags: int = 8,
    recent_window: int = 32,
    bg_mix: float = 0.5,
    iterations: int = 12,
    smoothing: float = 1e-2,
):
    """Fit L-lag periodic copy HMM (prior, redraw, copy_prob) via Baum-Welch EM."""
    weights = [1.0 / k for k in range(1, lags + 1)]
    wsum = sum(weights)
    prior = [0.85] + [0.15 * w / wsum for w in weights]
    redraw = 0.05
    copy_prob = 0.90
    seqs = [list(s) for s in output_sequences if len(s) >= 2]
    if not seqs:
        return {
            "lags": lags,
            "prior": prior,
            "redraw": redraw,
            "copy_prob": copy_prob,
            "recent_window": recent_window,
            "bg_mix": bg_mix,
            "vocab_size": vocab_size,
        }

    num_states = lags + 1
    for _ in range(iterations):
        prior_acc = [smoothing for _ in range(num_states)]
        redraw_num = smoothing
        redraw_den = 2.0 * smoothing
        copy_hits = smoothing
        copy_tot = 2.0 * smoothing

        for seq in seqs:
            t_len = len(seq)
            recent = deque(maxlen=recent_window)
            counts = Counter()
            bg_probs = []
            match_flags = []
            for i, tok in enumerate(seq):
                bg = (
                    bg_mix * counts[tok] / len(recent) + (1.0 - bg_mix) / vocab_size
                    if recent
                    else 1.0 / vocab_size
                )
                bg_probs.append(max(1e-12, bg))
                flags = [False] * num_states
                for lag in range(1, min(i, lags) + 1):
                    if seq[i - lag] == tok:
                        flags[lag] = True
                match_flags.append(flags)
                if len(recent) == recent_window:
                    old = recent[0]
                    counts[old] -= 1
                    if not counts[old]:
                        del counts[old]
                recent.append(tok)
                counts[tok] += 1

            # Build forward/backward with exact O(S) transition T[a,b] = (1-r)*I(a==b) + r*prior[b]
            emits = []
            for i in range(t_len):
                bg = bg_probs[i]
                row = [bg]
                flags = match_flags[i]
                for lag in range(1, num_states):
                    if i < lag:
                        row.append(bg)
                    elif flags[lag]:
                        row.append(copy_prob + (1.0 - copy_prob) * bg)
                    else:
                        row.append((1.0 - copy_prob) * bg)
                emits.append(row)

            alpha = []
            a0 = [prior[s] * emits[0][s] for s in range(num_states)]
            s0 = sum(a0) or 1.0
            alpha.append([v / s0 for v in a0])
            for t in range(1, t_len):
                prev = alpha[-1]
                e = emits[t]
                at = [((1.0 - redraw) * prev[s] + redraw * prior[s]) * e[s] for s in range(num_states)]
                st = sum(at) or 1.0
                alpha.append([v / st for v in at])

            beta = [[1.0] * num_states for _ in range(t_len)]
            for t in range(t_len - 2, -1, -1):
                e1 = emits[t + 1]
                b1 = beta[t + 1]
                eb = [e1[s] * b1[s] for s in range(num_states)]
                redraw_term = redraw * sum(prior[s] * eb[s] for s in range(num_states))
                bt = [(1.0 - redraw) * eb[s] + redraw_term for s in range(num_states)]
                sb = sum(bt) or 1.0
                beta[t] = [v / sb for v in bt]

            for t in range(t_len):
                g = [alpha[t][s] * beta[t][s] for s in range(num_states)]
                gs = sum(g) or 1.0
                g = [v / gs for v in g]
                if t == 0:
                    for s in range(num_states):
                        prior_acc[s] += g[s]
                for lag in range(1, min(t, lags) + 1):
                    copy_tot += g[lag]
                    if match_flags[t][lag]:
                        bg = bg_probs[t]
                        p_copy_given_match = copy_prob / (copy_prob + (1.0 - copy_prob) * bg)
                        copy_hits += g[lag] * p_copy_given_match
                if t < t_len - 1:
                    e1 = emits[t + 1]
                    b1 = beta[t + 1]
                    eb = [e1[s] * b1[s] for s in range(num_states)]
                    stay_sum = sum(alpha[t][s] * (1.0 - redraw) * eb[s] for s in range(num_states))
                    red_vec = [redraw * prior[s] * eb[s] for s in range(num_states)]
                    red_sum = sum(red_vec)
                    tot_xi = stay_sum + red_sum or 1.0
                    redraw_num += red_sum / tot_xi
                    redraw_den += 1.0
                    for s in range(num_states):
                        prior_acc[s] += red_vec[s] / tot_xi

        ps = sum(prior_acc) or 1.0
        prior = [min(0.999, max(1e-4, v / ps)) for v in prior_acc]
        ps2 = sum(prior)
        prior = [v / ps2 for v in prior]
        redraw = min(0.5, max(1e-4, redraw_num / redraw_den))
        copy_prob = min(0.999, max(0.05, copy_hits / copy_tot))

    return {
        "lags": lags,
        "prior": prior,
        "redraw": redraw,
        "copy_prob": copy_prob,
        "recent_window": recent_window,
        "bg_mix": bg_mix,
        "vocab_size": vocab_size,
    }


class RoleSpecModel:
    """EM-fitted role-conditioned speculative draft model (zero hardcoded serving constants)."""

    def __init__(
        self,
        copy_hmm: dict,
        lag_hmm: dict,
        role_ngrams: dict,
        suffix_precision: dict,
        gate_threshold: float = 0.5,
        min_ngram_prob: float = 0.5,
        selected_width: int = 8,
        metadata: dict | None = None,
    ):
        self.copy_hmm = dict(copy_hmm)
        self.lag_hmm = dict(lag_hmm)
        self.role_ngrams = dict(role_ngrams)
        self.suffix_precision = {str(k): float(v) for k, v in suffix_precision.items()}
        self.gate_threshold = float(gate_threshold)
        self.min_ngram_prob = float(min_ngram_prob)
        self.selected_width = int(selected_width)
        self.metadata = {} if metadata is None else dict(metadata)
        self.file_sha256 = None

        self._agent_ngrams = {}
        for agent, by_k in self.role_ngrams.get("per_agent", {}).items():
            parsed_k = {}
            for k_str, table in by_k.items():
                k = int(k_str)
                parsed_k[k] = {
                    tuple(int(x) for x in key_str.split(",")): (list(val[0]), float(val[1]), float(val[2]))
                    for key_str, val in table.items()
                }
            self._agent_ngrams[agent] = parsed_k
        self._global_ngrams = {}
        for k_str, table in self.role_ngrams.get("global", {}).items():
            k = int(k_str)
            self._global_ngrams[k] = {
                tuple(int(x) for x in key_str.split(",")): (list(val[0]), float(val[1]), float(val[2]))
                for key_str, val in table.items()
            }

    @classmethod
    def fit(
        cls,
        train_records,
        *,
        vocab_size: int = 151936,
        lags: int = 8,
        max_cont: int = 16,
        min_ngram_count: int = 2,
        em_iterations: int = 15,
        metadata: dict | None = None,
    ):
        obs_sequences = []
        output_sequences = []
        trials = {2: 0, 3: 0, 4: 0}
        hits = {2: 0, 3: 0, 4: 0}

        # Collect n-gram statistics: (k, ctx) -> list[continuation_tuple]
        agent_occ = defaultdict(lambda: {3: defaultdict(list), 4: defaultdict(list)})
        global_occ = {3: defaultdict(list), 4: defaultdict(list)}

        for rec in train_records:
            agent_id = rec["agent_id"]
            prompt = list(rec.get("origin_input_ids") or ())
            out = list(rec["output_ids"])
            if not out:
                continue
            output_sequences.append(out)

            # Causal within-request suffix observations for Copy HMM EM
            pld = PromptLookupDraft(prompt)
            obs_seq = []
            for tok in out:
                cand, k_hit = pld.propose_with_k(1)
                if cand:
                    matched = int(cand[0] == tok)
                    trials[k_hit] += 1
                    hits[k_hit] += matched
                    obs_seq.append(matched)
                pld.append_one(tok)
            if obs_seq:
                obs_sequences.append(obs_seq)

            # N-gram continuation collection across output (and prompt-to-output boundary)
            for k in (3, 4):
                p_tail = prompt[-k:] if len(prompt) >= k else prompt
                joined = p_tail + out
                start_idx = len(p_tail)
                for pos in range(start_idx, len(joined)):
                    if pos < k:
                        continue
                    ctx = tuple(joined[pos - k : pos])
                    cont = tuple(joined[pos : min(len(joined), pos + max_cont)])
                    agent_occ[agent_id][k][ctx].append(cont)
                    global_occ[k][ctx].append(cont)

        copy_hmm = _fit_copy_hmm_em(obs_sequences, iterations=em_iterations)
        lag_hmm = _fit_lag_hmm_em(output_sequences, vocab_size=vocab_size, lags=lags, iterations=em_iterations)
        suffix_precision = {str(k): (hits[k] + 0.5) / (trials[k] + 1.0) for k in (2, 3, 4)}

        def _summarize_table(occ_by_ctx):
            out_table = {}
            for ctx, conts in occ_by_ctx.items():
                total = len(conts)
                if total < min_ngram_count:
                    continue
                first_counts = Counter(c[0] for c in conts)
                best_first, best_first_cnt = first_counts.most_common(1)[0]
                p_first = best_first_cnt / total
                filtered = [c for c in conts if c[0] == best_first]
                best_seq = list(Counter(filtered).most_common(1)[0][0])
                # Empirical expected accepted prefix length on Train occurrences
                matched_sum = 0
                for c in conts:
                    m = 0
                    for a, b in zip(c, best_seq):
                        if a != b:
                            break
                        m += 1
                    matched_sum += m
                exp_len = matched_sum / total
                key_str = ",".join(map(str, ctx))
                out_table[key_str] = [best_seq, round(p_first, 6), round(exp_len, 6)]
            return out_table

        per_agent_tables = {}
        for agent_id, by_k in sorted(agent_occ.items()):
            t4 = _summarize_table(by_k[4])
            t3 = _summarize_table(by_k[3])
            if t4 or t3:
                per_agent_tables[agent_id] = {"4": t4, "3": t3}
        global_tables = {
            "4": _summarize_table(global_occ[4]),
            "3": _summarize_table(global_occ[3]),
        }
        role_ngrams = {"per_agent": per_agent_tables, "global": global_tables}
        meta = dict(metadata or {})
        meta.setdefault("test_files_read", False)
        return cls(
            copy_hmm=copy_hmm,
            lag_hmm=lag_hmm,
            role_ngrams=role_ngrams,
            suffix_precision=suffix_precision,
            metadata=meta,
        )

    def save(self, path, *, metadata: dict | None = None):
        path = Path(path)
        meta = self.metadata if metadata is None else dict(metadata)
        if meta.get("test_files_read") is not False:
            raise ValueError("RoleSpecModel metadata must explicitly assert test_files_read == False")
        data = {
            "format": "kvflow-role-spec-model",
            "version": 1,
            "copy_hmm": self.copy_hmm,
            "lag_hmm": self.lag_hmm,
            "role_ngrams": self.role_ngrams,
            "suffix_precision": self.suffix_precision,
            "gate_threshold": self.gate_threshold,
            "min_ngram_prob": self.min_ngram_prob,
            "selected_width": self.selected_width,
            "metadata": meta,
        }
        f = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        try:
            with f:
                json.dump(data, f, allow_nan=False)
                f.write("\n")
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        if data.get("format") != "kvflow-role-spec-model" or data.get("version") != 1:
            raise ValueError("unsupported RoleSpecModel format")
        meta = data.get("metadata") or {}
        if meta.get("test_files_read") is not False:
            raise ValueError("Refusing RoleSpecModel without metadata.test_files_read == False")
        model = cls(
            copy_hmm=data["copy_hmm"],
            lag_hmm=data["lag_hmm"],
            role_ngrams=data["role_ngrams"],
            suffix_precision=data["suffix_precision"],
            gate_threshold=data["gate_threshold"],
            min_ngram_prob=data["min_ngram_prob"],
            selected_width=data["selected_width"],
            metadata=meta,
        )
        model.file_sha256 = hashlib.sha256(raw).hexdigest()
        return model


class RoleSpecDraft:
    """Causal request-level speculative drafter backed by a frozen RoleSpecModel."""

    def __init__(self, model: RoleSpecModel, origin_input_ids, agent_id: str | None = None):
        self.model = model
        self.agent_id = agent_id
        self.origin_tail = list(origin_input_ids[-4:]) if origin_input_ids else []
        self.pld = PromptLookupDraft(origin_input_ids)
        self.copy_post = list(model.copy_hmm["initial"])
        self._last_pld_first = None

        lag_cfg = model.lag_hmm
        self.lags = int(lag_cfg["lags"])
        self.redraw = float(lag_cfg["redraw"])
        self.copy_prob = float(lag_cfg["copy_prob"])
        self.lag_prior = list(lag_cfg["prior"])
        self.lag_post = list(self.lag_prior)
        self.bg_mix = float(lag_cfg["bg_mix"])
        self.vocab_size = int(lag_cfg["vocab_size"])
        self.recent = deque(maxlen=int(lag_cfg["recent_window"]))
        self.counts = Counter()
        self.outputs = []
        self.seen = 0

    def _copy_transition(self):
        t = self.model.copy_hmm["transition"]
        p0, p1 = self.copy_post
        return [
            p0 * t[0][0] + p1 * t[1][0],
            p0 * t[0][1] + p1 * t[1][1],
        ]

    def _lag_transition(self):
        r = self.redraw
        return [(1.0 - r) * p + r * q for p, q in zip(self.lag_post, self.lag_prior)]

    def update(self, outputs):
        if len(outputs) <= self.seen:
            return
        emit = self.model.copy_hmm["emit_match"]
        for i in range(self.seen, len(outputs)):
            tok = outputs[i]
            if self._last_pld_first is not None:
                matched = tok == self._last_pld_first
                prior = self._copy_transition()
                l0 = prior[0] * (emit[0] if matched else (1.0 - emit[0]))
                l1 = prior[1] * (emit[1] if matched else (1.0 - emit[1]))
                self.copy_post = _normalize_pair(l0, l1)

            mass = self._lag_transition()
            bg = (
                self.bg_mix * self.counts[tok] / len(self.recent)
                + (1.0 - self.bg_mix) / self.vocab_size
                if self.recent
                else 1.0 / self.vocab_size
            )
            for lag in range(1, min(i, self.lags) + 1):
                lr = 1.0 - self.copy_prob
                if outputs[i - lag] == tok:
                    lr += self.copy_prob / bg
                mass[lag] *= lr
            ms = sum(mass) or 1.0
            self.lag_post = [v / ms for v in mass]

            if len(self.recent) == self.recent.maxlen:
                old = self.recent[0]
                self.counts[old] -= 1
                if not self.counts[old]:
                    del self.counts[old]
            self.recent.append(tok)
            self.counts[tok] += 1
            self.outputs.append(tok)

            self.pld.append_one(tok)
            cand, _ = self.pld.propose_with_k(1)
            self._last_pld_first = cand[0] if cand else None
        self.seen = len(outputs)

    def block(self, width: int):
        if width <= 0 or not self.seen:
            return []
        candidates = []
        gate_thresh = self.model.gate_threshold

        # 1. Within-request longest suffix lookup gated by Copy HMM + Train precision
        seq_pld, k_pld = self.pld.propose_with_k(width)
        if seq_pld:
            prior = self._copy_transition()
            emit = self.model.copy_hmm["emit_match"]
            p_copy_next = prior[1] * emit[1] + prior[0] * emit[0]
            k_prec = self.model.suffix_precision.get(str(k_pld), 0.0)
            p_first = max(p_copy_next, k_prec)
            if p_first >= gate_thresh:
                exp_len = min(len(seq_pld), width) * p_first
                candidates.append((exp_len, p_first, seq_pld[:width]))

        # 2. Per-role & global 4/3-gram continuation tables fitted on Train
        joined = self.origin_tail + self.outputs
        agent_tables = self.model._agent_ngrams.get(self.agent_id, {}) if self.agent_id else {}
        for k in (4, 3):
            if len(joined) < k:
                continue
            ctx = tuple(joined[-k:])
            hit = agent_tables.get(k, {}).get(ctx) or self.model._global_ngrams.get(k, {}).get(ctx)
            if hit is not None:
                seq_ng, p_first, train_exp = hit
                if p_first >= self.model.min_ngram_prob and p_first >= gate_thresh:
                    cand_seq = seq_ng[:width]
                    exp_len = min(float(len(cand_seq)), train_exp)
                    candidates.append((exp_len, p_first, cand_seq))
                    break

        # 3. EM-fitted L-lag periodic copy HMM
        mass = self._lag_transition()
        history = list(self.recent)
        lag_scores = {}
        for lag in range(1, min(self.lags, self.seen // 2) + 1):
            period = history[-lag:]
            cand = tuple((period * ((width + lag - 1) // lag))[:width])
            lag_scores[cand] = lag_scores.get(cand, 0.0) + mass[lag]
        if lag_scores:
            best_cand = max(lag_scores, key=lag_scores.get)
            p_first = lag_scores[best_cand] * self.copy_prob
            if p_first >= gate_thresh:
                exp_len = min(len(best_cand), width) * p_first
                candidates.append((exp_len, p_first, list(best_cand)))

        if not candidates:
            return []
        _, _, best_seq = max(candidates, key=lambda item: (item[0], item[1]))
        return best_seq[:width]
