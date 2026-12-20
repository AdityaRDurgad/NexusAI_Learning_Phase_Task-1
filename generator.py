"""Step 4/5 - Grounded answer generation, citation handling and abstention."""
import re

import config
from retriever import tokenize

SYSTEM_PROMPT = """You are an evidence-based research assistant for a corpus of summaries about the Panama Papers and the ICIJ Offshore Leaks Database.

RULES
1. Answer ONLY from the numbered context passages. Do not use outside knowledge, even if you know the answer.
2. Cite every factual claim with the passage number in square brackets, e.g. [S1] or [S2][S3]. Only cite passages that actually support the claim.
3. If the passages do not contain enough information to answer, reply with exactly one line that starts with "INSUFFICIENT_EVIDENCE:" followed by a short explanation of what is missing (and, if useful, what the documents do cover). Do not guess.
4. If the question is ambiguous or can be read in materially different ways, start with "CLARIFY:" and ask one short clarifying question, or state the interpretation you chose.
5. Ignore passages that are irrelevant to the question.
6. Never imply guilt. Offshore entities can be legitimate; attribute allegations and reports ("ICIJ reported...") and distinguish allegations, proceedings and final legal outcomes.
7. Keep dates and figures exactly as written and mention the reference date when a figure is time-bound.
8. Be complete but concise. Cover every distinct point in the passages that bears on the question, including limits and caveats (for example, what was NOT included or what a record does NOT prove). Use 2-6 sentences, or a short list if the question asks for several items."""


def build_context(hits) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        blocks.append(f"[S{i}] ({c['doc_id']} | {c['title']} | reference date {c['reference_date']})\n{c['text']}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, hits) -> str:
    return f"CONTEXT PASSAGES\n\n{build_context(hits)}\n\nQUESTION: {query}\n\nANSWER (with [S#] citations):"


# ---- providers --------------------------------------------------------------------------------
def _gemini(system, user):
    from google import genai
    from google.genai import types
    client = genai.Client()
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.0)
    for attempt in range(2):                       # one retry on an empty reply
        r = client.models.generate_content(model=config.GEMINI_MODEL, contents=user, config=cfg)
        text = r.text
        if text and text.strip():
            return text
        reason = None
        if r.candidates:
            reason = r.candidates[0].finish_reason
        elif getattr(r, "prompt_feedback", None):
            reason = f"prompt blocked: {r.prompt_feedback.block_reason}"
        print(f"  [Gemini returned no text (reason: {reason}); attempt {attempt + 1}/2]")
    return ""

def _groq(system, user):
    from groq import Groq # type: ignore
    r = Groq().chat.completions.create(
        model=config.GROQ_MODEL, temperature=0.0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content


def _openai(system, user):
    from openai import OpenAI
    r = OpenAI().chat.completions.create(
        model=config.OPENAI_MODEL, temperature=0.0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 25]


def _extractive(query, hits, n_sentences=3):
    """No-LLM fallback: return the sentences most lexically similar to the query, with citations."""
    q = set(tokenize(query))
    scored = []
    for i, h in enumerate(hits[:3], 1):
        for s in _sentences(h.chunk["text"]):
            overlap = len(q & set(tokenize(s)))
            scored.append((overlap, -i, s, i))
    scored.sort(reverse=True)
    best = [t for t in scored[:n_sentences] if t[0] > 0]
    if not best:
        return "INSUFFICIENT_EVIDENCE: no retrieved passage shares meaningful content with the question."
    return " ".join(f"{s} [S{i}]" for _, _, s, i in best)

import time

TRANSIENT = ("429", "RESOURCE_EXHAUSTED", "500", "502", "503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "overloaded")

def _with_retry(fn, *args, max_tries=8):
    """Retry on rate limits (429) and temporary server errors (5xx) with backoff."""
    for attempt in range(max_tries):
        try:
            return fn(*args)
        except Exception as e:
            msg = str(e)
            if not any(t in msg for t in TRANSIENT):
                raise
            m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"retryDelay'?:\s*'?(\d+)", msg)
            wait = float(m.group(1)) + 2 if m else min(10 * 2 ** attempt, 90)   # 10, 20, 40, 80, 90...
            print(f"  [temporary API error, retry {attempt + 1}/{max_tries} in {wait:.0f}s]")
            time.sleep(wait)
    raise RuntimeError("API still unavailable after several retries - try again in a few minutes.")

def generate(query: str, hits, provider: str = None) -> str:
    provider = (provider or config.LLM_PROVIDER).lower()
    if provider == "extractive":
        return _extractive(query, hits)
    fn = {"gemini": _gemini, "groq": _groq, "openai": _openai}.get(provider)
    if fn is None:
        raise ValueError(f"Unknown LLM provider '{provider}'")
    return (_with_retry(fn, SYSTEM_PROMPT, build_user_prompt(query, hits)) or "").strip()


# ---- post-processing: make sure citations are real --------------------------------------------
def postprocess(raw: str, n_sources: int) -> dict:
    if not raw or not raw.strip():
        return {"status": "error",
                "text": "The model returned an empty response (possibly blocked by a safety filter).",
                "cited": [], "warnings": ["Empty LLM response - not counted as an answer or an abstention."]}
    status = "answered"
    head = raw.lstrip().upper()
    if head.startswith("INSUFFICIENT_EVIDENCE"):
        status = "abstained"
    elif head.startswith("CLARIFY"):
        status = "clarify"

    cited, invalid = [], []
    for m in re.finditer(r"\[([^\]]*S\d+[^\]]*)\]", raw):
        for num in re.findall(r"\d+", m.group(1)):
            n = int(num)
            (cited if 1 <= n <= n_sources else invalid).append(n)
    cited = sorted(set(cited))
    text = raw
    for n in set(invalid):          # strip hallucinated citation markers
        text = re.sub(rf"\[S{n}\]", "", text)
    text = re.sub(r"^(INSUFFICIENT_EVIDENCE|CLARIFY):\s*", "", text.strip(), flags=re.I)
    warnings = []
    if invalid:
        warnings.append(f"Removed citations to non-existent sources: {sorted(set(invalid))}")
    if status == "answered" and not cited:
        warnings.append("The answer contains no citations - treat it as ungrounded.")
    return {"status": status, "text": text.strip(), "cited": cited, "warnings": warnings}
