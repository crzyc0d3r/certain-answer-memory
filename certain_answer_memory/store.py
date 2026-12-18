"""Order-independent versioned fact, deletion, and dependency-rule store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from types import CodeType
from typing import Any, Callable, Iterable, Mapping, Sequence, Union

GLOBAL_ENTITY = "$global"


class _NoDerivationType:
    """Sentinel indicating a dependency rule does not derive a value on a branch."""

    def __repr__(self) -> str:
        return "NO_DERIVATION"


NO_DERIVATION = _NoDerivationType()


@dataclass(frozen=True, order=True)
class FactKey:
    """Functional key `(entity, attribute)` enforcing at most one active value per repair."""

    entity: str
    attribute: str

    def __post_init__(self) -> None:
        if not isinstance(self.entity, str) or not self.entity.strip():
            raise ValueError("FactKey.entity must be a non-empty string.")
        if not isinstance(self.attribute, str) or not self.attribute.strip():
            raise ValueError("FactKey.attribute must be a non-empty string.")
        if self.entity != self.entity.strip() or self.attribute != self.attribute.strip():
            object.__setattr__(self, "entity", self.entity.strip())
            object.__setattr__(self, "attribute", self.attribute.strip())

    @classmethod
    def parse(cls, raw: Union["FactKey", tuple[str, str], str]) -> "FactKey":
        """Normalize `'key'`, `'entity.attribute'`, `(entity, attribute)`, or `FactKey`."""
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, tuple):
            if len(raw) != 2 or not all(isinstance(part, str) for part in raw):
                raise ValueError(
                    "Tuple key must have exactly two string elements: (entity, attribute)."
                )
            return cls(entity=raw[0].strip(), attribute=raw[1].strip())
        if isinstance(raw, str):
            cleaned = raw.strip()
            if not cleaned:
                raise ValueError("Key string cannot be empty.")
            parts = cleaned.split(".")
            if len(parts) == 1:
                return cls(entity=GLOBAL_ENTITY, attribute=parts[0].strip())
            if len(parts) == 2:
                if not parts[0].strip() or not parts[1].strip():
                    raise ValueError(f"Invalid dotted key: {raw!r}")
                return cls(entity=parts[0].strip(), attribute=parts[1].strip())
            raise ValueError(
                f"String fact key {raw!r} has more than one '.'; use 'entity.attribute', "
                "'key', or pass an explicit (entity, attribute) tuple."
            )
        raise TypeError(f"Unsupported key type: {type(raw).__name__}")

    @property
    def label(self) -> str:
        if self.entity == GLOBAL_ENTITY:
            return self.attribute
        return f"{self.entity}.{self.attribute}"

    def __str__(self) -> str:
        return self.label


KeyInput = Union[FactKey, tuple[str, str], str]


def normalize_valid_time(
    valid_time: Union[int, float, str, datetime, None],
) -> float | None:
    """Convert optional timestamp/date into canonical UTC epoch/logical float."""
    if valid_time is None:
        return None
    if isinstance(valid_time, bool):
        raise TypeError("valid_time cannot be a boolean.")
    if isinstance(valid_time, (int, float)):
        numeric = float(valid_time)
        if not math.isfinite(numeric):
            raise ValueError("valid_time must be finite.")
        return numeric
    if isinstance(valid_time, datetime):
        dt = valid_time if valid_time.tzinfo is not None else valid_time.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    if isinstance(valid_time, str):
        text = valid_time.strip()
        if not text:
            return None
        try:
            numeric = float(text)
        except ValueError:
            iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
            try:
                dt = datetime.fromisoformat(iso_text)
            except ValueError as exc:
                raise ValueError(f"Cannot parse valid_time string: {valid_time!r}") from exc
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return float(dt.timestamp())
        if not math.isfinite(numeric):
            raise ValueError("valid_time must be finite.")
        return numeric
    raise TypeError(f"Unsupported valid_time type: {type(valid_time).__name__}")


def freeze_value(value: Any) -> Any:
    """Freeze mutable collection values into hashable deterministic forms."""
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Float fact values must be finite.")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, Mapping):
        frozen_items = [
            (freeze_value(k), freeze_value(v)) for k, v in value.items()
        ]
        frozen_items.sort(key=lambda pair: canonical_value_token(pair[0]))
        return tuple(frozen_items)
    if isinstance(value, (set, frozenset)):
        frozen_elems = [freeze_value(item) for item in value]
        frozen_elems.sort(key=canonical_value_token)
        return tuple(frozen_elems)
    raise TypeError(f"Unsupported fact value type: {type(value).__name__}")


def _type_tagged_structure(value: Any) -> list[Any]:
    if value is None:
        return ["null", None]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", value]
    if isinstance(value, float):
        # Normalize -0.0 to 0.0 for deterministic canonical encoding
        normalized = 0.0 if value == 0.0 else value
        return ["float", normalized]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, tuple):
        return ["tuple", [_type_tagged_structure(item) for item in value]]
    if isinstance(value, list):
        return ["tuple", [_type_tagged_structure(item) for item in value]]
    if isinstance(value, Mapping):
        entries = [
            [_type_tagged_structure(k), _type_tagged_structure(v)]
            for k, v in value.items()
        ]
        entries.sort(key=lambda item: json.dumps(item[0], separators=(",", ":")))
        return ["map", entries]
    raise TypeError(f"Cannot canonicalize value of type {type(value).__name__}")


def canonical_value_token(value: Any) -> str:
    """Return a collision-free, type-tagged canonical JSON string for `value`."""
    return json.dumps(
        _type_tagged_structure(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def _sha256_prefix(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _validate_trust(trust: int) -> int:
    if isinstance(trust, bool) or not isinstance(trust, int):
        raise TypeError("trust must be an integer tier.")
    return trust


@dataclass(frozen=True)
class FactVersion:
    """Versioned assertion assigning `value` to functional `key`."""

    key: FactKey
    value: Any
    trust: int = 1
    valid_time: float | None = None
    source: str = ""
    derived_by: str | None = None
    derived_from: tuple[str, ...] = ()
    version_id: str = field(init=False)

    def __post_init__(self) -> None:
        if self.value is None:
            raise ValueError("FactVersion.value cannot be None; use DeletionVersion to retract a key.")
        norm_key = FactKey.parse(self.key)
        norm_val = freeze_value(self.value)
        norm_trust = _validate_trust(self.trust)
        norm_vt = normalize_valid_time(self.valid_time)
        norm_source = str(self.source).strip()
        norm_from = tuple(sorted(str(v_id) for v_id in self.derived_from))

        object.__setattr__(self, "key", norm_key)
        object.__setattr__(self, "value", norm_val)
        object.__setattr__(self, "trust", norm_trust)
        object.__setattr__(self, "valid_time", norm_vt)
        object.__setattr__(self, "source", norm_source)
        object.__setattr__(self, "derived_from", norm_from)

        prefix = "derv" if self.derived_by is not None else "fact"
        digest = _sha256_prefix(
            {
                "kind": prefix,
                "entity": norm_key.entity,
                "attribute": norm_key.attribute,
                "value": canonical_value_token(norm_val),
                "trust": norm_trust,
                "valid_time": norm_vt,
                "source": norm_source,
                "derived_by": self.derived_by,
                "derived_from": list(norm_from),
            }
        )
        object.__setattr__(self, "version_id", f"{prefix}:{digest}")

    @property
    def is_deletion(self) -> bool:
        return False

    @property
    def outcome_token(self) -> str:
        return canonical_value_token(self.value)


@dataclass(frozen=True)
class DeletionVersion:
    """Versioned deletion (tombstone/retraction) for functional `key`."""

    key: FactKey
    trust: int = 1
    valid_time: float | None = None
    source: str = ""
    reason: str = ""
    version_id: str = field(init=False)

    def __post_init__(self) -> None:
        norm_key = FactKey.parse(self.key)
        norm_trust = _validate_trust(self.trust)
        norm_vt = normalize_valid_time(self.valid_time)
        norm_source = str(self.source).strip()
        norm_reason = str(self.reason).strip()

        object.__setattr__(self, "key", norm_key)
        object.__setattr__(self, "trust", norm_trust)
        object.__setattr__(self, "valid_time", norm_vt)
        object.__setattr__(self, "source", norm_source)
        object.__setattr__(self, "reason", norm_reason)

        digest = _sha256_prefix(
            {
                "kind": "del",
                "entity": norm_key.entity,
                "attribute": norm_key.attribute,
                "trust": norm_trust,
                "valid_time": norm_vt,
                "source": norm_source,
                "reason": norm_reason,
            }
        )
        object.__setattr__(self, "version_id", f"del:{digest}")

    @property
    def is_deletion(self) -> bool:
        return True

    @property
    def value(self) -> None:
        return None

    @property
    def outcome_token(self) -> str:
        return '["deleted",null]'


KeyVersion = Union[FactVersion, DeletionVersion]


def _code_fingerprint(code: CodeType) -> dict[str, Any]:
    consts: list[Any] = []
    for const in code.co_consts:
        if isinstance(const, CodeType):
            consts.append(["code", _code_fingerprint(const)])
        elif const is None or isinstance(const, (bool, int, float, str)):
            consts.append(["lit", canonical_value_token(const)])
        elif isinstance(const, tuple):
            try:
                consts.append(["tuple", canonical_value_token(const)])
            except TypeError:
                consts.append(["repr_type", type(const).__name__])
        else:
            consts.append(["type", type(const).__name__])
    return {
        "co_code": code.co_code.hex(),
        "co_names": list(code.co_names),
        "co_varnames": list(code.co_varnames),
        "co_argcount": code.co_argcount,
        "co_consts": consts,
    }


def _callable_fingerprint(fn: Callable[..., Any]) -> dict[str, Any]:
    code = getattr(fn, "__code__", None)
    closure_tokens: list[str] = []
    closure = getattr(fn, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                cell_val = cell.cell_contents
                closure_tokens.append(canonical_value_token(freeze_value(cell_val)))
            except Exception:
                closure_tokens.append(type(cell).__name__)
    if isinstance(code, CodeType):
        return {
            "qualname": getattr(fn, "__qualname__", getattr(fn, "__name__", "callable")),
            "code": _code_fingerprint(code),
            "closure": closure_tokens,
        }
    return {
        "callable_type": type(fn).__qualname__,
    }


@dataclass(frozen=True)
class DependencyRule:
    """Functional derivation rule propagating source key values to a target key."""

    source_keys: tuple[FactKey, ...]
    target_key: FactKey
    derive_fn: Callable[..., Any] = field(repr=False)
    name: str = ""
    trust: int | None = None
    trust_policy: str = "min"
    mapping: tuple[tuple[Any, Any], ...] | None = None
    template: str | None = None
    rule_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not callable(self.derive_fn):
            raise TypeError("DependencyRule.derive_fn must be callable.")
        norm_sources = tuple(FactKey.parse(k) for k in self.source_keys)
        if not norm_sources:
            raise ValueError("DependencyRule must specify at least one source key.")
        norm_target = FactKey.parse(self.target_key)
        if self.trust is not None:
            _validate_trust(self.trust)
        if self.trust_policy not in ("min", "fixed"):
            raise ValueError("trust_policy must be 'min' or 'fixed'.")
        if self.trust_policy == "fixed" and self.trust is None:
            raise ValueError("trust_policy='fixed' requires an integer `trust` value.")

        object.__setattr__(self, "source_keys", norm_sources)
        object.__setattr__(self, "target_key", norm_target)
        object.__setattr__(self, "name", str(self.name).strip())

        if self.mapping is not None:
            spec_payload: dict[str, Any] = {
                "mode": "mapping",
                "entries": [
                    [canonical_value_token(k), canonical_value_token(v)]
                    for k, v in self.mapping
                ],
            }
        elif self.template is not None:
            spec_payload = {"mode": "template", "template": self.template}
        else:
            spec_payload = {
                "mode": "callable",
                "callable": _callable_fingerprint(self.derive_fn),
            }

        digest = _sha256_prefix(
            {
                "kind": "rule",
                "sources": [[k.entity, k.attribute] for k in norm_sources],
                "target": [norm_target.entity, norm_target.attribute],
                "name": self.name,
                "trust": self.trust,
                "trust_policy": self.trust_policy,
                "spec": spec_payload,
            }
        )
        object.__setattr__(self, "rule_id", f"rule:{digest}")

    def derive_version(
        self,
        source_versions: Sequence[FactVersion],
    ) -> FactVersion | None:
        """Evaluate the rule on concrete `source_versions` inside one repair branch."""
        if len(source_versions) != len(self.source_keys):
            raise ValueError("source_versions count must match source_keys count.")
        source_values = [sv.value for sv in source_versions]
        result = self.derive_fn(*source_values)
        if result is None or result is NO_DERIVATION:
            return None

        min_source_trust = min(sv.trust for sv in source_versions)
        if self.trust_policy == "fixed":
            assert self.trust is not None
            derived_trust = self.trust
        elif self.trust is not None:
            derived_trust = min(self.trust, min_source_trust)
        else:
            derived_trust = min_source_trust

        if all(sv.valid_time is not None for sv in source_versions):
            derived_vt: float | None = max(
                sv.valid_time for sv in source_versions if sv.valid_time is not None
            )
        else:
            derived_vt = None

        source_label = f"derived:{self.name or self.rule_id}"
        return FactVersion(
            key=self.target_key,
            value=result,
            trust=derived_trust,
            valid_time=derived_vt,
            source=source_label,
            derived_by=self.rule_id,
            derived_from=tuple(sv.version_id for sv in source_versions),
        )


def build_dependency_rule(
    *,
    source: KeyInput | None = None,
    sources: Sequence[KeyInput] | None = None,
    target: KeyInput,
    derive_fn: Callable[..., Any] | None = None,
    mapping: Mapping[Any, Any] | None = None,
    template: str | None = None,
    trust: int | None = None,
    trust_policy: str = "min",
    name: str = "",
) -> DependencyRule:
    """Construct an order-independent `DependencyRule` from mapping, template, or callable."""
    if (source is None) == (sources is None):
        raise ValueError("Specify exactly one of `source` (single key) or `sources` (key list).")
    if source is not None:
        parsed_sources = (FactKey.parse(source),)
    else:
        assert sources is not None
        parsed_sources = tuple(FactKey.parse(k) for k in sources)

    parsed_target = FactKey.parse(target)
    modes_chosen = sum(x is not None for x in (derive_fn, mapping, template))
    if modes_chosen != 1:
        raise ValueError(
            "Specify exactly one derivation mechanism: `derive_fn`, `mapping`, or `template`."
        )

    frozen_mapping: tuple[tuple[Any, Any], ...] | None = None
    if mapping is not None:
        items: list[tuple[Any, Any]] = []
        lookup: dict[str, Any] = {}
        for raw_k, raw_v in mapping.items():
            fk = freeze_value(raw_k)
            fv = freeze_value(raw_v)
            if fv is None:
                raise ValueError("Rule mapping target value cannot be None.")
            items.append((fk, fv))
            if len(parsed_sources) == 1:
                lookup[canonical_value_token(fk)] = fv
            else:
                if not isinstance(fk, tuple) or len(fk) != len(parsed_sources):
                    raise ValueError(
                        "Multi-source rule mapping keys must be tuples matching `len(sources)`."
                    )
                lookup[canonical_value_token(fk)] = fv
        items.sort(key=lambda pair: canonical_value_token(pair[0]))
        frozen_mapping = tuple(items)
        arity = len(parsed_sources)

        def _map_lookup(*vals: Any) -> Any:
            key_obj = vals[0] if arity == 1 else tuple(vals)
            token = canonical_value_token(freeze_value(key_obj))
            return lookup.get(token, NO_DERIVATION)

        chosen_fn: Callable[..., Any] = _map_lookup
    elif template is not None:
        tmpl = str(template)

        def _tmpl_format(*vals: Any) -> str:
            return tmpl.format(*vals)

        chosen_fn = _tmpl_format
    else:
        assert derive_fn is not None
        chosen_fn = derive_fn

    return DependencyRule(
        source_keys=parsed_sources,
        target_key=parsed_target,
        derive_fn=chosen_fn,
        name=name,
        trust=trust,
        trust_policy=trust_policy,
        mapping=frozen_mapping,
        template=template,
    )


class MemoryStore:
    """Order-independent versioned key-constraint memory store."""

    def __init__(self) -> None:
        self._versions_by_key: dict[FactKey, dict[str, KeyVersion]] = {}
        self._rules_by_id: dict[str, DependencyRule] = {}
        self._component_repairs_cache: dict[int, Any] = {}

    def _get_cached_component_repairs(self, max_fixpoint_steps: int) -> Any:
        return self._component_repairs_cache.get(max_fixpoint_steps)

    def _set_cached_component_repairs(self, max_fixpoint_steps: int, value: Any) -> None:
        self._component_repairs_cache[max_fixpoint_steps] = value

    def add_fact(
        self,
        key: KeyInput,
        value: Any,
        *,
        trust: int = 1,
        valid_time: Union[int, float, str, datetime, None] = None,
        source: str = "",
    ) -> FactVersion:
        """Insert a versioned fact assertion under functional key `key`."""
        version = FactVersion(
            key=FactKey.parse(key),
            value=value,
            trust=trust,
            valid_time=valid_time,
            source=source,
        )
        self.add_version(version)
        return version

    def add_deletion(
        self,
        key: KeyInput,
        *,
        trust: int = 1,
        valid_time: Union[int, float, str, datetime, None] = None,
        source: str = "",
        reason: str = "",
    ) -> DeletionVersion:
        """Insert a versioned deletion under functional key `key`."""
        deletion = DeletionVersion(
            key=FactKey.parse(key),
            trust=trust,
            valid_time=valid_time,
            source=source,
            reason=reason,
        )
        self.add_version(deletion)
        return deletion

    def add_version(self, version: KeyVersion) -> KeyVersion:
        """Insert an already-constructed `FactVersion` or `DeletionVersion` idempotently."""
        if not isinstance(version, (FactVersion, DeletionVersion)):
            raise TypeError(f"Expected FactVersion or DeletionVersion, got {type(version).__name__}")
        bucket = self._versions_by_key.setdefault(version.key, {})
        existing = bucket.get(version.version_id)
        if existing is not None:
            return existing
        bucket[version.version_id] = version
        self._component_repairs_cache.clear()
        return version

    def add_rule(
        self,
        source: KeyInput | None = None,
        target: KeyInput | None = None,
        derive_fn: Callable[..., Any] | None = None,
        *,
        sources: Sequence[KeyInput] | None = None,
        mapping: Mapping[Any, Any] | None = None,
        template: str | None = None,
        trust: int | None = None,
        trust_policy: str = "min",
        name: str = "",
    ) -> DependencyRule:
        """Register a functional dependency derivation rule idempotently."""
        if isinstance(source, DependencyRule):
            rule = source
        else:
            if target is None:
                raise ValueError("`target` key is required when adding a dependency rule.")
            rule = build_dependency_rule(
                source=source,
                sources=sources,
                target=target,
                derive_fn=derive_fn,
                mapping=mapping,
                template=template,
                trust=trust,
                trust_policy=trust_policy,
                name=name,
            )
        existing = self._rules_by_id.get(rule.rule_id)
        if existing is not None:
            return existing
        self._rules_by_id[rule.rule_id] = rule
        self._component_repairs_cache.clear()
        return rule

    def add_rule_object(self, rule: DependencyRule) -> DependencyRule:
        """Insert an already-constructed `DependencyRule` idempotently."""
        if not isinstance(rule, DependencyRule):
            raise TypeError(f"Expected DependencyRule, got {type(rule).__name__}")
        existing = self._rules_by_id.get(rule.rule_id)
        if existing is not None:
            return existing
        self._rules_by_id[rule.rule_id] = rule
        self._component_repairs_cache.clear()
        return rule

    def keys(self) -> tuple[FactKey, ...]:
        """Return all explicitly or rule-referenced functional keys in canonical order."""
        key_set: set[FactKey] = set(self._versions_by_key.keys())
        for rule in self._rules_by_id.values():
            key_set.add(rule.target_key)
            key_set.update(rule.source_keys)
        return tuple(sorted(key_set))

    def versions_for(self, key: KeyInput) -> tuple[KeyVersion, ...]:
        """Return all stored base versions for `key` in canonical order."""
        parsed = FactKey.parse(key)
        bucket = self._versions_by_key.get(parsed)
        if not bucket:
            return ()
        return tuple(bucket[v_id] for v_id in sorted(bucket.keys()))

    def all_versions(self) -> tuple[KeyVersion, ...]:
        """Return all stored base versions across all keys in canonical order."""
        items: list[KeyVersion] = []
        for key in sorted(self._versions_by_key.keys()):
            bucket = self._versions_by_key[key]
            for v_id in sorted(bucket.keys()):
                items.append(bucket[v_id])
        return tuple(items)

    def rules(self) -> tuple[DependencyRule, ...]:
        """Return all dependency rules in canonical order."""
        return tuple(self._rules_by_id[r_id] for r_id in sorted(self._rules_by_id.keys()))

    def rules_targeting(self, key: KeyInput) -> tuple[DependencyRule, ...]:
        """Return all rules whose target is `key`, sorted canonically."""
        parsed = FactKey.parse(key)
        matched = [r for r in self._rules_by_id.values() if r.target_key == parsed]
        matched.sort(key=lambda r: r.rule_id)
        return tuple(matched)

    def clone_from_items(self, items: Iterable[Union[KeyVersion, DependencyRule]]) -> "MemoryStore":
        """Build a new store from an iterable of versions and rules."""
        other = MemoryStore()
        for item in items:
            if isinstance(item, DependencyRule):
                other.add_rule_object(item)
            else:
                other.add_version(item)
        return other

    def repairs(self) -> tuple[Any, ...]:
        """Compute all maximal preferred repairs of this store."""
        from .repairs import generate_preferred_repairs

        return generate_preferred_repairs(self)

    def query(self, query: Any) -> Any:
        """Evaluate a rooted path query under preferred-repair certain-answer semantics."""
        from .query import evaluate_query

        return evaluate_query(self, query)
