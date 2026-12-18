"""Stdlib HTTP LLM adapter with automatic deterministic rule-based fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any, Callable, Literal
import urllib.error
import urllib.request

from .query import PathQuery
from .store import FactKey, GLOBAL_ENTITY, MemoryStore, normalize_valid_time

BackendName = Literal["openai", "anthropic", "deterministic"]

_TRUST_WORDS: dict[str, int] = {
    "verified": 3,
    "system": 3,
    "audit": 3,
    "authoritative": 3,
    "admin": 3,
    "official": 2,
    "confirmed": 2,
    "high": 2,
    "user": 2,
    "operator": 2,
    "note": 1,
    "report": 1,
    "assistant": 1,
    "medium": 1,
    "session": 1,
    "default": 1,
    "rumor": 0,
    "unverified": 0,
    "guess": 0,
    "low": 0,
    "tentative": 0,
}


@dataclass(frozen=True)
class ExtractedFact:
    """Structured versioned fact parsed from raw text."""

    key: FactKey
    value: Any
    trust: int = 1
    valid_time: float | None = None
    source: str = ""


@dataclass(frozen=True)
class ExtractedDeletion:
    """Structured versioned deletion parsed from raw text."""

    key: FactKey
    trust: int = 1
    valid_time: float | None = None
    source: str = ""
    reason: str = ""


@dataclass(frozen=True)
class ExtractedRule:
    """Structured dependency derivation rule parsed from raw text."""

    source_key: FactKey
    target_key: FactKey
    mapping: tuple[tuple[Any, Any], ...] | None = None
    template: str | None = None
    trust: int | None = None
    name: str = ""


@dataclass(frozen=True)
class ExtractionBundle:
    """Collection of structured memory records extracted from a transcript."""

    facts: tuple[ExtractedFact, ...]
    deletions: tuple[ExtractedDeletion, ...]
    rules: tuple[ExtractedRule, ...]
    backend: BackendName

    def apply_to(self, store: MemoryStore) -> None:
        """Insert all extracted facts, deletions, and rules into `store`."""
        for fact in self.facts:
            store.add_fact(
                fact.key,
                fact.value,
                trust=fact.trust,
                valid_time=fact.valid_time,
                source=fact.source,
            )
        for deletion in self.deletions:
            store.add_deletion(
                deletion.key,
                trust=deletion.trust,
                valid_time=deletion.valid_time,
                source=deletion.source,
                reason=deletion.reason,
            )
        for rule in self.rules:
            if rule.mapping is not None:
                store.add_rule(
                    source=rule.source_key,
                    target=rule.target_key,
                    mapping=dict(rule.mapping),
                    trust=rule.trust,
                    name=rule.name,
                )
            elif rule.template is not None:
                store.add_rule(
                    source=rule.source_key,
                    target=rule.target_key,
                    template=rule.template,
                    trust=rule.trust,
                    name=rule.name,
                )


def _parse_scalar_literal(raw: str) -> Any:
    text = raw.strip()
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"')
        or (text[0] == "'" and text[-1] == "'")
    ):
        return text[1:-1]

    # Strip trailing sentence punctuation on unquoted tokens (preserving floats)
    if text.endswith((".", ";")) and not re.match(r"^[+-]?\d+\.\d+$", text):
        text = text[:-1].strip()
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"')
        or (text[0] == "'" and text[-1] == "'")
    ):
        return text[1:-1]

    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if re.match(r"^[+-]?\d+$", text):
        return int(text)
    if re.match(r"^[+-]?\d+\.\d+$", text):
        return float(text)
    return text


def _parse_key_phrase(raw: str) -> FactKey:
    text = raw.strip().strip("?.!;")
    text = re.sub(r"^(?:the|a|an)\s+", "", text, flags=re.IGNORECASE).strip()

    of_match = re.match(r"^([A-Za-z0-9_-]+)\s+of\s+([A-Za-z0-9_:-]+)$", text, flags=re.IGNORECASE)
    if of_match:
        attr, ent = of_match.group(1), of_match.group(2)
        return FactKey(entity=ent, attribute=attr)

    poss_match = re.match(r"^([A-Za-z0-9_:-]+)'s\s+([A-Za-z0-9_-]+)$", text)
    if poss_match:
        ent, attr = poss_match.group(1), poss_match.group(2)
        return FactKey(entity=ent, attribute=attr)

    return FactKey.parse(text)


def _extract_line_metadata(line: str) -> tuple[str, int, float | None, str]:
    """Strip metadata annotations (`[trust=2, t=10]`, speaker tags) and return clean body."""
    trust = 1
    trust_explicit = False
    valid_time: float | None = None
    source = ""
    working = line.strip()

    # Leading bullet markers
    working = re.sub(r"^[-*]\s+", "", working)

    # Leading or trailing bracketed/parenthesized metadata blocks
    meta_blocks: list[str] = []

    while True:
        lead = re.match(r"^(?:\[([^\]]+)\]|(?:\(([^)]+)\)))\s*:?\s*", working)
        if not lead:
            break
        block = lead.group(1) if lead.group(1) is not None else lead.group(2)
        assert block is not None
        meta_blocks.append(block)
        working = working[lead.end() :].strip()

    while True:
        trail = re.search(r"\s*(?:\[([^\]]+)\]|(?:\(([^)]+)\)))\s*\.?$", working)
        if not trail:
            break
        block = trail.group(1) if trail.group(1) is not None else trail.group(2)
        assert block is not None
        # Only consume trailing parens/brackets if they look like metadata
        if not re.search(
            r"(?:trust|time|valid_time|source|t\s*=|@|\d{4}-\d{2}-\d{2}|"
            r"verified|system|audit|official|confirmed|rumor|unverified|low|high|medium|note|report)",
            block,
            flags=re.IGNORECASE,
        ):
            break
        meta_blocks.append(block)
        working = working[: trail.start()].strip()

    # Optional speaker prefix like `Audit:` or `Note:` or `Rumor:`
    speaker_match = re.match(
        r"^([A-Za-z][A-Za-z0-9_-]{1,24})\s*:\s+(.+)$",
        working,
    )
    if speaker_match and speaker_match.group(1).lower() not in ("rule", "fact", "delete", "retract", "remove"):
        speaker = speaker_match.group(1)
        low_speaker = speaker.lower()
        if low_speaker in _TRUST_WORDS:
            if not trust_explicit:
                trust = _TRUST_WORDS[low_speaker]
            if not source:
                source = low_speaker
            working = speaker_match.group(2).strip()

    for block in meta_blocks:
        for token in re.split(r"[,;|]", block):
            part = token.strip()
            if not part:
                continue
            t_num = re.match(r"^trust\s*[:=]\s*([+-]?\d+)$", part, flags=re.IGNORECASE)
            if t_num:
                trust = int(t_num.group(1))
                trust_explicit = True
                continue
            t_word = re.match(r"^trust\s*[:=]\s*([A-Za-z]+)$", part, flags=re.IGNORECASE)
            if t_word and t_word.group(1).lower() in _TRUST_WORDS:
                if not trust_explicit:
                    trust = _TRUST_WORDS[t_word.group(1).lower()]
                continue
            src_m = re.match(r"^source\s*[:=]\s*(.+)$", part, flags=re.IGNORECASE)
            if src_m:
                source = src_m.group(1).strip()
                continue
            vt_m = re.match(
                r"^(?:t|time|valid_time|at)\s*[:=]?\s*@?(.+)$",
                part,
                flags=re.IGNORECASE,
            )
            if vt_m:
                try:
                    valid_time = normalize_valid_time(vt_m.group(1).strip())
                    continue
                except ValueError:
                    pass
            if part.startswith("@"):
                try:
                    valid_time = normalize_valid_time(part[1:].strip())
                    continue
                except ValueError:
                    pass
            if re.match(r"^\d{4}-\d{2}-\d{2}(?:[T\s].+)?$", part):
                try:
                    valid_time = normalize_valid_time(part)
                    continue
                except ValueError:
                    pass
            for word in part.lower().split():
                if word in _TRUST_WORDS and not trust_explicit:
                    trust = _TRUST_WORDS[word]

    # Inline `@ 2026-05-01` or `on 2026-05-01` at end of statement
    inline_date = re.search(
        r"\s+(?:on|at|@)\s+(\d{4}-\d{2}-\d{2}(?:T[0-9:.+-]+Z?)?)\s*\.?$",
        working,
        flags=re.IGNORECASE,
    )
    if inline_date and valid_time is None:
        valid_time = normalize_valid_time(inline_date.group(1))
        working = working[: inline_date.start()].strip()

    return working, trust, valid_time, source


def extract_deterministic(transcript: str) -> ExtractionBundle:
    """Deterministically extract structured facts, deletions, and rules from transcript text."""
    facts: list[ExtractedFact] = []
    deletions: list[ExtractedDeletion] = []
    rules: list[ExtractedRule] = []
    conditional_mappings: dict[tuple[FactKey, FactKey, int | None], dict[Any, Any]] = {}

    for raw_line in transcript.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue

        body, trust, valid_time, source = _extract_line_metadata(stripped)
        if not body:
            continue

        # 1. Explicit RULE template: `RULE a.b -> c.d template https://{0}.internal`
        tmpl_match = re.match(
            r"^RULE\s+(.+?)\s*->\s*(.+?)\s+template\s+(.+)$",
            body,
            flags=re.IGNORECASE,
        )
        if tmpl_match:
            src_key = _parse_key_phrase(tmpl_match.group(1))
            tgt_key = _parse_key_phrase(tmpl_match.group(2))
            tmpl = str(_parse_scalar_literal(tmpl_match.group(3)))
            rules.append(
                ExtractedRule(
                    source_key=src_key,
                    target_key=tgt_key,
                    template=tmpl,
                    trust=None,
                )
            )
            continue

        # 2. Explicit RULE mapping: `RULE a.b -> c.d: x => y, z => w`
        rule_map_match = re.match(
            r"^RULE\s+(.+?)\s*->\s*(.+?)\s*:\s*(.+)$",
            body,
            flags=re.IGNORECASE,
        )
        if rule_map_match:
            src_key = _parse_key_phrase(rule_map_match.group(1))
            tgt_key = _parse_key_phrase(rule_map_match.group(2))
            pairs_blob = rule_map_match.group(3)
            mapping_entries: list[tuple[Any, Any]] = []
            for entry in pairs_blob.split(","):
                item = entry.strip()
                if not item:
                    continue
                pair_m = re.match(r"^(.+?)\s*(?:=>|->|=|:)\s*(.+)$", item)
                if not pair_m:
                    raise ValueError(f"Invalid rule mapping pair {item!r} in line {raw_line!r}")
                k_val = _parse_scalar_literal(pair_m.group(1))
                v_val = _parse_scalar_literal(pair_m.group(2))
                mapping_entries.append((k_val, v_val))
            rules.append(
                ExtractedRule(
                    source_key=src_key,
                    target_key=tgt_key,
                    mapping=tuple(mapping_entries),
                    trust=None,
                )
            )
            continue

        # 3. Natural-language conditional rule: `Whenever/If <src> is <sval>, [then] <tgt> is <tval>`
        cond_match = re.match(
            r"^(?:whenever|if|when)\s+(.+?)\s+(?:is|=|equals)\s+(.+?)\s*(?:,\s*(?:then\s+)?|\s+then\s+)(.+?)\s+(?:is|=|becomes)\s+(.+)$",
            body,
            flags=re.IGNORECASE,
        )
        if cond_match:
            src_key = _parse_key_phrase(cond_match.group(1))
            src_val = _parse_scalar_literal(cond_match.group(2))
            tgt_key = _parse_key_phrase(cond_match.group(3))
            tgt_val = _parse_scalar_literal(cond_match.group(4))
            bucket = conditional_mappings.setdefault((src_key, tgt_key, None), {})
            bucket[src_val] = tgt_val
            continue

        # 4. Explicit DELETE / RETRACT / REMOVE
        del_cmd_match = re.match(
            r"^(?:DELETE|RETRACT|REMOVE)\s+(.+)$",
            body,
            flags=re.IGNORECASE,
        )
        if del_cmd_match:
            del_key = _parse_key_phrase(del_cmd_match.group(1))
            deletions.append(
                ExtractedDeletion(
                    key=del_key,
                    trust=trust,
                    valid_time=valid_time,
                    source=source,
                )
            )
            continue

        # 5. Natural-language deletion: `<key> was deleted / retracted / removed`
        del_nl_match = re.match(
            r"^(.+?)\s+(?:was|is)\s+(?:deleted|retracted|removed|cleared)\.?$",
            body,
            flags=re.IGNORECASE,
        )
        if del_nl_match:
            del_key = _parse_key_phrase(del_nl_match.group(1))
            deletions.append(
                ExtractedDeletion(
                    key=del_key,
                    trust=trust,
                    valid_time=valid_time,
                    source=source,
                )
            )
            continue

        # 6. Explicit `FACT <key> = <value>` or `<key> = <value>`
        eq_match = re.match(
            r"^(?:FACT\s+)?([A-Za-z0-9_:-]+(?:\.[A-Za-z0-9_-]+)?)\s*=\s*(.+)$",
            body,
            flags=re.IGNORECASE,
        )
        if eq_match:
            fkey = FactKey.parse(eq_match.group(1))
            fval = _parse_scalar_literal(eq_match.group(2))
            facts.append(
                ExtractedFact(
                    key=fkey,
                    value=fval,
                    trust=trust,
                    valid_time=valid_time,
                    source=source,
                )
            )
            continue

        # 7. Dotted key colon assignment: `entity.attr: value`
        colon_match = re.match(
            r"^([A-Za-z0-9_:-]+\.[A-Za-z0-9_-]+)\s*:\s*(.+)$",
            body,
        )
        if colon_match:
            fkey = FactKey.parse(colon_match.group(1))
            fval = _parse_scalar_literal(colon_match.group(2))
            facts.append(
                ExtractedFact(
                    key=fkey,
                    value=fval,
                    trust=trust,
                    valid_time=valid_time,
                    source=source,
                )
            )
            continue

        # 8. Natural language `<subject phrase> is <value>`
        is_match = re.match(
            r"^(.+?)\s+(?:is|equals|was set to)\s+(.+)$",
            body,
            flags=re.IGNORECASE,
        )
        if is_match:
            fkey = _parse_key_phrase(is_match.group(1))
            fval = _parse_scalar_literal(is_match.group(2))
            facts.append(
                ExtractedFact(
                    key=fkey,
                    value=fval,
                    trust=trust,
                    valid_time=valid_time,
                    source=source,
                )
            )
            continue

        raise ValueError(f"Unrecognized transcript statement: {raw_line!r}")

    for (src_key, tgt_key, r_trust), mp in conditional_mappings.items():
        rules.append(
            ExtractedRule(
                source_key=src_key,
                target_key=tgt_key,
                mapping=tuple(mp.items()),
                trust=r_trust,
            )
        )

    return ExtractionBundle(
        facts=tuple(facts),
        deletions=tuple(deletions),
        rules=tuple(rules),
        backend="deterministic",
    )


def _align_entity_case(entity: str, store: MemoryStore | None) -> str:
    if store is None or entity == GLOBAL_ENTITY:
        return entity
    known_entities = {k.entity for k in store.keys() if k.entity != GLOBAL_ENTITY}
    if entity in known_entities:
        return entity
    lower_map = {e.lower(): e for e in sorted(known_entities)}
    return lower_map.get(entity.lower(), entity)


def translate_question_deterministic(
    question: str,
    store: MemoryStore | None = None,
) -> PathQuery:
    """Deterministically translate a natural-language question or path string into `PathQuery`."""
    text = question.strip()
    if not text:
        raise ValueError("Question cannot be empty.")

    # Strip trailing question marks / periods and conversational prefixes
    text = text.rstrip("?.! ").strip()
    text = re.sub(
        r"^(?:what\s+is|who\s+is|where\s+is|which\s+is|tell\s+me|find|get|query|show\s+me|resolve)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = re.sub(r"^(?:the|a|an)\s+", "", text, flags=re.IGNORECASE).strip()

    if "->" in text:
        pq = PathQuery.parse(text)
        return PathQuery(root=_align_entity_case(pq.root, store), path=pq.path)

    # Split English prepositional `of` chains (e.g. `office of the lead of alice's team`)
    if re.search(r"\s+of\s+", text, flags=re.IGNORECASE):
        of_chunks = re.split(r"\s+of\s+", text, flags=re.IGNORECASE)
        of_chunks = [
            re.sub(r"^(?:the|a|an)\s+", "", chunk.strip(), flags=re.IGNORECASE).strip()
            for chunk in of_chunks
            if chunk.strip()
        ]
        of_chunks.reverse()
    else:
        of_chunks = [text]

    segments: list[str] = []
    for chunk in of_chunks:
        for poss_part in re.split(r"'s\s+", chunk):
            cleaned_part = re.sub(
                r"^(?:the|a|an)\s+",
                "",
                poss_part.strip(),
                flags=re.IGNORECASE,
            ).strip()
            for dot_seg in cleaned_part.split("."):
                tok = dot_seg.strip()
                if tok:
                    segments.append(tok)

    if not segments:
        raise ValueError(f"Could not extract query path from question: {question!r}")

    if len(segments) == 1:
        return PathQuery(root=GLOBAL_ENTITY, path=(segments[0],))

    aligned_root = _align_entity_case(segments[0], store)
    return PathQuery(root=aligned_root, path=tuple(segments[1:]))


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


_EXTRACTION_SYSTEM_PROMPT = (
    "Extract structured memory items as strict JSON with keys 'facts', 'deletions', and 'rules'. "
    "Each item in 'facts' has {'key': 'entity.attr_or_key', 'value': scalar, 'trust': int, "
    "'valid_time': number_or_iso_or_null, 'source': str}. "
    "Each item in 'deletions' has {'key': 'entity.attr_or_key', 'trust': int, "
    "'valid_time': number_or_iso_or_null, 'source': str}. "
    "Each item in 'rules' has {'source_key': str, 'target_key': str, "
    "'mapping': [[src_val, tgt_val], ...] or null, 'template': str or null}. "
    "Respond with JSON only."
)

_QUERY_SYSTEM_PROMPT = (
    "Translate the user's question into a rooted functional path query as strict JSON: "
    "{'root': 'entity_or_$global', 'path': ['hop1', 'hop2']}. Respond with JSON only."
)


class TranscriptAdapter:
    """Optional OpenAI / Anthropic stdlib `urllib.request` adapter with deterministic fallback."""

    def __init__(
        self,
        *,
        openai_api_key: str | None = None,
        openai_model: str | None = None,
        openai_base_url: str | None = None,
        anthropic_api_key: str | None = None,
        anthropic_model: str | None = None,
        anthropic_base_url: str | None = None,
        timeout_seconds: float = 20.0,
        fallback_on_error: bool = True,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.openai_api_key = (
            openai_api_key
            if openai_api_key is not None
            else os.environ.get("OPENAI_API_KEY", "")
        ).strip()
        self.openai_model = (
            openai_model
            if openai_model is not None
            else os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        ).strip()
        self.openai_base_url = (
            openai_base_url
            if openai_base_url is not None
            else os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
        ).strip()

        self.anthropic_api_key = (
            anthropic_api_key
            if anthropic_api_key is not None
            else os.environ.get("ANTHROPIC_API_KEY", "")
        ).strip()
        self.anthropic_model = (
            anthropic_model
            if anthropic_model is not None
            else os.environ.get("ANTHROPIC_MODEL", "")
        ).strip()
        self.anthropic_base_url = (
            anthropic_base_url
            if anthropic_base_url is not None
            else os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/messages")
        ).strip()

        self.timeout_seconds = timeout_seconds
        self.fallback_on_error = fallback_on_error
        self._urlopen = opener or urllib.request.urlopen

    @property
    def active_backend(self) -> BackendName:
        if self.openai_api_key:
            return "openai"
        if self.anthropic_api_key and self.anthropic_model:
            return "anthropic"
        return "deterministic"

    def _call_llm_json(self, system_prompt: str, user_text: str) -> dict[str, Any]:
        backend = self.active_backend
        if backend == "openai":
            payload = {
                "model": self.openai_model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
            }
            req = urllib.request.Request(
                self.openai_base_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.openai_api_key}",
                },
                method="POST",
            )
            with self._urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_body = json.loads(resp.read().decode("utf-8"))
            content = raw_body["choices"][0]["message"]["content"]
            return json.loads(_strip_json_fences(content))

        if backend == "anthropic":
            payload = {
                "model": self.anthropic_model,
                "max_tokens": 1024,
                "temperature": 0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_text}],
            }
            req = urllib.request.Request(
                self.anthropic_base_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self.anthropic_api_key,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with self._urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_body = json.loads(resp.read().decode("utf-8"))
            blocks = raw_body.get("content", [])
            text_content = "".join(
                block.get("text", "") for block in blocks if isinstance(block, dict)
            )
            return json.loads(_strip_json_fences(text_content))

        raise RuntimeError("No external LLM backend configured.")

    def extract_transcript(self, transcript: str) -> ExtractionBundle:
        """Extract structured memory items via configured LLM or deterministic fallback."""
        backend = self.active_backend
        if backend == "deterministic":
            return extract_deterministic(transcript)

        try:
            data = self._call_llm_json(_EXTRACTION_SYSTEM_PROMPT, transcript)
            facts = tuple(
                ExtractedFact(
                    key=FactKey.parse(item["key"]),
                    value=item["value"],
                    trust=int(item.get("trust", 1)),
                    valid_time=normalize_valid_time(item.get("valid_time")),
                    source=str(item.get("source", "")),
                )
                for item in data.get("facts", [])
            )
            deletions = tuple(
                ExtractedDeletion(
                    key=FactKey.parse(item["key"]),
                    trust=int(item.get("trust", 1)),
                    valid_time=normalize_valid_time(item.get("valid_time")),
                    source=str(item.get("source", "")),
                    reason=str(item.get("reason", "")),
                )
                for item in data.get("deletions", [])
            )
            rules_list: list[ExtractedRule] = []
            for item in data.get("rules", []):
                raw_map = item.get("mapping")
                if isinstance(raw_map, dict):
                    mp_tuple: tuple[tuple[Any, Any], ...] | None = tuple(raw_map.items())
                elif isinstance(raw_map, list):
                    mp_tuple = tuple((pair[0], pair[1]) for pair in raw_map)
                else:
                    mp_tuple = None
                rules_list.append(
                    ExtractedRule(
                        source_key=FactKey.parse(item["source_key"]),
                        target_key=FactKey.parse(item["target_key"]),
                        mapping=mp_tuple,
                        template=item.get("template"),
                        trust=int(item["trust"]) if item.get("trust") is not None else None,
                        name=str(item.get("name", "")),
                    )
                )
            return ExtractionBundle(
                facts=facts,
                deletions=deletions,
                rules=tuple(rules_list),
                backend=backend,
            )
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ):
            if not self.fallback_on_error:
                raise
            return extract_deterministic(transcript)

    def ingest_transcript(self, store: MemoryStore, transcript: str) -> ExtractionBundle:
        """Extract memory items from `transcript` and populate `store`."""
        bundle = self.extract_transcript(transcript)
        bundle.apply_to(store)
        return bundle

    def translate_question(
        self,
        question: str,
        store: MemoryStore | None = None,
    ) -> PathQuery:
        """Translate a natural-language question into a rooted `PathQuery`."""
        backend = self.active_backend
        if backend == "deterministic":
            return translate_question_deterministic(question, store=store)

        try:
            data = self._call_llm_json(_QUERY_SYSTEM_PROMPT, question)
            root = _align_entity_case(str(data["root"]), store)
            path = tuple(str(hop) for hop in data["path"])
            return PathQuery(root=root, path=path)
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ):
            if not self.fallback_on_error:
                raise
            return translate_question_deterministic(question, store=store)
