"""Checks 1 and 2 applied to a whole overview.

For each sentence:
  Check 1  keep only cited PMIDs that were among the abstracts given to the LLM
  Check 2  for each kept PMID, entailment = max over that abstract's premise windows
           -> label: entailed (>= threshold) | contradicted | not_entailed
  Sentence supported  if at least one citation is entailed ("single"),
                      or, when it cites several abstracts, their best windows together
                      entail it ("combined": claims that synthesize two studies).
"""
from __future__ import annotations

import copy

from ..config import VerifierConfig
from ..schemas import CitationVerdict, Hit, ParsedSentence, SentenceResult
from ..text_utils import content_tokens
from .citation_check import check_citations
from .scorers import PairScorer
from .windows import premise_candidates


class Verifier:
    def __init__(self, scorer: PairScorer, cfg: VerifierConfig | None = None):
        self.scorer = scorer
        self.cfg = cfg or VerifierConfig()
        self._candidate_cache: dict[tuple, list[str]] = {}
        # An LLM judge reads whole abstracts well, so it gets one premise per citation
        # (title + abstract) instead of many short NLI windows: far fewer API calls.
        self.whole_abstract = self.cfg.scorer.lower() == "llm_judge"

    # -- building blocks -------------------------------------------------------------
    def candidates(self, hit: Hit) -> list[str]:
        key = (hit.pmid, hit.title, hit.abstract)
        if key not in self._candidate_cache and self.whole_abstract:
            self._candidate_cache[key] = [hit.text] if hit.text.strip() else []
        if key not in self._candidate_cache:
            c = self.cfg
            self._candidate_cache[key] = premise_candidates(
                hit, c.window_size, c.window_stride, c.include_title, c.include_full_abstract,
                c.title_in_windows)
        return self._candidate_cache[key]

    def score_max(self, items: list[tuple[str, list[str]]]) -> list[tuple[float, float, str]]:
        """items: (hypothesis, premise candidates). Returns per item
        (max entailment, max contradiction, premise with max entailment)."""
        flat: list[tuple[str, str]] = []
        owner: list[int] = []
        for i, (hypothesis, premises) in enumerate(items):
            for premise in premises:
                flat.append((premise, hypothesis))
                owner.append(i)
        best = [(0.0, 0.0, "") for _ in items]
        if not flat:
            return best
        scores = self.scorer.score(flat)
        for (premise, _), i, (ent, con) in zip(flat, owner, scores):
            b_ent, b_con, b_prem = best[i]
            if ent > b_ent or not b_prem:
                b_ent, b_prem = ent, premise
            best[i] = (b_ent, max(b_con, con), b_prem)
        return best

    def _reason(self, premise: str, hypothesis: str) -> str:
        explain = getattr(self.scorer, "reason", None)
        return explain(premise, hypothesis) if callable(explain) else ""

    def label(self, entailment: float, contradiction: float) -> str:
        if entailment >= self.cfg.threshold:
            return "entailed"
        if contradiction >= self.cfg.contradiction_threshold:
            return "contradicted"
        return "not_entailed"

    def evidence_window(self, hit: Hit, sentence: str) -> str:
        """The window of `hit` sharing the most content words with the sentence. Used to build
        the premise for the combined (multi-citation) check: when no single window entails the
        sentence, NLI scores are all low and say little about which window holds the facts."""
        c = self.cfg
        cands = premise_candidates(hit, c.window_size, c.window_stride, c.include_title,
                                   include_full_abstract=False,
                                   title_in_windows=c.title_in_windows) or self.candidates(hit)
        toks = set(content_tokens(sentence))
        return max(cands, key=lambda c: (len(toks & set(content_tokens(c))), -len(c)))

    def support_score(self, hypothesis: str, hit: Hit) -> tuple[float, float, str]:
        return self.score_max([(hypothesis, self.candidates(hit))])[0]

    # -- whole overview --------------------------------------------------------------
    def verify(self, sentences: list[ParsedSentence], hits: list[Hit],
               answerable: bool = True) -> list[SentenceResult]:
        given = {h.pmid: h for h in hits}
        results: list[SentenceResult] = []
        jobs: list[tuple[int, str]] = []
        for idx, ps in enumerate(sentences):
            valid, dropped = check_citations(ps.raw_pmids, given)
            res = SentenceResult(index=idx, text=ps.text, pmids=valid,
                                 raw_pmids=list(ps.raw_pmids), dropped_pmids=dropped)
            if not valid:
                res.support_mode = "abstention" if not answerable else "uncited"
            results.append(res)
            jobs.extend((idx, p) for p in valid)

        scored = self.score_max([(results[i].text, self.candidates(given[p])) for i, p in jobs])
        for (i, p), (ent, con, prem) in zip(jobs, scored):
            results[i].details[p] = CitationVerdict(p, ent, con, self.label(ent, con), prem,
                                                    self._reason(prem, results[i].text))

        combine: list[SentenceResult] = []
        for r in results:
            if r.support_mode in ("abstention", "uncited"):
                continue
            r.contradicted = any(v.label == "contradicted" for v in r.details.values())
            if any(v.label == "entailed" for v in r.details.values()):
                r.supported, r.support_mode = True, "single"
            else:
                r.supported, r.support_mode = False, "none"
                if self.cfg.combine_citations and len(r.pmids) >= 2:
                    combine.append(r)
        if combine:
            if self.whole_abstract:
                pairs = [("\n\n".join(f"[PMID {p}] {given[p].text}" for p in r.pmids), r.text)
                         for r in combine]
            else:
                pairs = [(" ".join(self.evidence_window(given[p], r.text) for p in r.pmids),
                          r.text) for r in combine]
            for r, (premise, _), (ent, _con) in zip(combine, pairs, self.scorer.score(pairs)):
                r.combined_entailment = ent
                r.combined_reason = self._reason(premise, r.text)
                if ent >= self.cfg.threshold:
                    r.supported, r.support_mode = True, "combined"
        return results


def relabel(result: dict, threshold: float, contradiction_threshold: float | None = None) -> dict:
    """Re-apply a different threshold to a saved overview (no model calls). Used for threshold
    sweeps and sensitivity tables."""
    con_t = threshold if contradiction_threshold is None else contradiction_threshold
    out = copy.deepcopy(result)
    for s in out.get("sentences", []):
        if s.get("support_mode") in ("abstention", "uncited"):
            continue
        any_entailed = False
        any_contra = False
        for pmid, d in (s.get("details") or {}).items():
            if d["entailment"] >= threshold:
                d["label"] = "entailed"
                any_entailed = True
            elif d["contradiction"] >= con_t:
                d["label"] = "contradicted"
                any_contra = True
            else:
                d["label"] = "not_entailed"
            s["verdicts"][pmid] = d["entailment"]
        combined = s.get("combined_entailment")
        if any_entailed:
            s["supported"], s["support_mode"] = True, "single"
        elif combined is not None and combined >= threshold:
            s["supported"], s["support_mode"] = True, "combined"
        else:
            s["supported"], s["support_mode"] = False, "none"
        s["contradicted"] = any_contra
    scored = [s for s in out.get("sentences", []) if s.get("support_mode") != "abstention"]
    out["support_rate"] = (round(sum(s["supported"] for s in scored) / len(scored), 4)
                           if scored else None)
    return out
