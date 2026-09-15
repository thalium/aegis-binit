#!/usr/bin/env python3
import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# A key names the mnemonic. An optional `/QUALIFIER` suffix keeps two specs
# of one mnemonic apart - the string MOVSD expanded from MOVS$(SZ) and the
# scalar SSE2 MOVSD - and is stripped from the instruction name.
INSTRUCTION_KEY_RE = re.compile(
    r"^[A-Z][A-Z0-9]*(\$\([A-Z][A-Z0-9]*\))?(/[A-Z][A-Z0-9]*)?$"
)
PLACEHOLDER_TOKEN_RE = re.compile(r"\$\(([A-Z][A-Z0-9]*)\)")
VALID_FLAGS = {"OF", "SF", "ZF", "AF", "CF", "PF"}


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class InstructionSpec:
    name: str
    args: list[list[str]]
    url: str
    implicit_reads: list[str]
    implicit_writes: list[str]
    stack_read: bool
    stack_write: bool
    value_pool: str
    undefined_flags: list[str]
    control_flow: bool
    source_key: str
    # Optional: floating-point SSE forms whose result depends on the rounding
    # and denormal controls. Defaulted so callers that build a spec by hand
    # need not know about it.
    mxcsr: bool = False
    # Optional: VEX-encoded forms. Their vector operands are backed by the
    # 256-bit `ymmN` state fields and the register destination is seeded.
    avx: bool = False


@dataclass(frozen=True)
class InstructionDatabase:
    schema: str | None
    placeholders: dict[str, list[str]]
    instructions: dict[str, InstructionSpec]


def _expect_type(value: Any, expected: type, path: str) -> None:
    if not isinstance(value, expected):
        raise ParseError(
            f"{path}: expected {expected.__name__}, got {type(value).__name__}"
        )


def _validate_placeholder_values(name: str, values: Any, path: str) -> list[str]:
    _expect_type(values, list, path)
    if not values:
        raise ParseError(f"{path}: placeholder list must not be empty")

    normalized: list[str] = []
    seen = set()
    for i, item in enumerate(values):
        item_path = f"{path}[{i}]"
        _expect_type(item, str, item_path)
        if not item:
            raise ParseError(f"{item_path}: value must be non-empty")
        if item in seen:
            raise ParseError(f"{path}: duplicate value '{item}'")
        seen.add(item)
        normalized.append(item)

    return normalized


def _validate_args(args: Any, path: str) -> list[list[str]]:
    _expect_type(args, list, path)
    if not args:
        raise ParseError(f"{path}: must contain at least one operand form")

    parsed_args: list[list[str]] = []
    seen_forms: set[tuple[str, ...]] = set()
    for i, operand_form in enumerate(args):
        form_path = f"{path}[{i}]"
        _expect_type(operand_form, list, form_path)

        normalized_form: list[str] = []
        for j, operand in enumerate(operand_form):
            operand_path = f"{form_path}[{j}]"
            _expect_type(operand, str, operand_path)
            if not operand:
                raise ParseError(f"{operand_path}: operand must be non-empty")
            normalized_form.append(operand)

        key = tuple(normalized_form)
        if key in seen_forms:
            raise ParseError(f"{path}: duplicate operand form {normalized_form}")
        seen_forms.add(key)
        parsed_args.append(normalized_form)

    return parsed_args


def _validate_undefined_flags(flags: Any, path: str) -> list[str]:
    if flags is None:
        return []
    _expect_type(flags, list, path)
    if not flags:
        raise ParseError(f"{path}: must not be empty when provided")

    parsed: list[str] = []
    seen = set()
    for i, flag in enumerate(flags):
        flag_path = f"{path}[{i}]"
        _expect_type(flag, str, flag_path)
        if flag not in VALID_FLAGS:
            raise ParseError(
                f"{flag_path}: invalid flag '{flag}', expected one of {sorted(VALID_FLAGS)}"
            )
        if flag in seen:
            raise ParseError(f"{path}: duplicate flag '{flag}'")
        seen.add(flag)
        parsed.append(flag)

    return parsed


def _validate_state_fields(fields: Any, path: str) -> list[str]:
    if fields is None:
        return []
    _expect_type(fields, list, path)
    if not fields:
        raise ParseError(f"{path}: must not be empty when provided")

    parsed: list[str] = []
    seen = set()
    for i, field in enumerate(fields):
        field_path = f"{path}[{i}]"
        _expect_type(field, str, field_path)
        if not field:
            raise ParseError(f"{field_path}: field must be non-empty")
        if field in seen:
            raise ParseError(f"{path}: duplicate field '{field}'")
        seen.add(field)
        parsed.append(field)

    return parsed


VALID_VALUE_POOLS = {"default", "mmx", "x87"}


def _validate_value_pool(value: Any, path: str) -> str:
    if value is None:
        return "default"
    _expect_type(value, str, path)
    if value not in VALID_VALUE_POOLS:
        raise ParseError(
            f"{path}: unknown value pool '{value}'; "
            f"expected one of {sorted(VALID_VALUE_POOLS)}"
        )
    return value


def _validate_optional_bool(value: Any, path: str) -> bool:
    if value is None:
        return False
    _expect_type(value, bool, path)
    return value


def _parse_instruction_spec(name: str, spec: Any, path: str) -> InstructionSpec:
    _expect_type(spec, dict, path)

    allowed_keys = {
        "args",
        "url",
        "implicit_reads",
        "implicit_writes",
        "stack_read",
        "stack_write",
        "value_pool",
        "mxcsr",
        "avx",
        "undefined_flags",
        "control_flow",
    }
    extra = set(spec.keys()) - allowed_keys
    if extra:
        raise ParseError(f"{path}: unknown properties {sorted(extra)}")

    if "args" not in spec:
        raise ParseError(f"{path}: missing required property 'args'")
    if "url" not in spec:
        raise ParseError(f"{path}: missing required property 'url'")

    args = _validate_args(spec["args"], f"{path}.args")

    url = spec["url"]
    _expect_type(url, str, f"{path}.url")
    if not url:
        raise ParseError(f"{path}.url: must be non-empty")

    undefined_flags = _validate_undefined_flags(
        spec.get("undefined_flags"), f"{path}.undefined_flags"
    )
    implicit_reads = _validate_state_fields(
        spec.get("implicit_reads"), f"{path}.implicit_reads"
    )
    implicit_writes = _validate_state_fields(
        spec.get("implicit_writes"), f"{path}.implicit_writes"
    )
    stack_read = _validate_optional_bool(spec.get("stack_read"), f"{path}.stack_read")
    stack_write = _validate_optional_bool(
        spec.get("stack_write"), f"{path}.stack_write"
    )
    control_flow = _validate_optional_bool(
        spec.get("control_flow"), f"{path}.control_flow"
    )
    value_pool = _validate_value_pool(spec.get("value_pool"), f"{path}.value_pool")
    mxcsr = _validate_optional_bool(spec.get("mxcsr"), f"{path}.mxcsr")
    avx = _validate_optional_bool(spec.get("avx"), f"{path}.avx")

    return InstructionSpec(
        name=name,
        args=args,
        url=url,
        implicit_reads=implicit_reads,
        implicit_writes=implicit_writes,
        stack_read=stack_read,
        stack_write=stack_write,
        value_pool=value_pool,
        mxcsr=mxcsr,
        avx=avx,
        undefined_flags=undefined_flags,
        control_flow=control_flow,
        source_key=name,
    )


def instruction_name(key: str) -> str:
    """The mnemonic a spec key names, without its `/QUALIFIER` suffix."""
    return key.split("/", 1)[0]


def parse_instruction_json(
    file_path: str | Path, expand_templates: bool = True
) -> InstructionDatabase:
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    _expect_type(raw, dict, "$")

    schema = raw.get("$schema")
    if schema is not None:
        _expect_type(schema, str, "$.$schema")

    placeholders: dict[str, list[str]] = {}
    instructions: dict[str, InstructionSpec] = {}

    for key, value in raw.items():
        if key == "$schema":
            continue

        if key.startswith("$(") and key.endswith(")"):
            placeholders[key] = _validate_placeholder_values(key, value, f"$.{key}")
            continue

        if not INSTRUCTION_KEY_RE.fullmatch(key):
            raise ParseError(f"$.{key}: invalid key format")

        base_spec = _parse_instruction_spec(instruction_name(key), value, f"$.{key}")

        placeholder_match = PLACEHOLDER_TOKEN_RE.search(key)
        if not placeholder_match or not expand_templates:
            if key in instructions:
                raise ParseError(f"$.{key}: duplicate instruction name after parsing")
            instructions[key] = base_spec
            continue

        token_name = placeholder_match.group(1)
        token = f"$({token_name})"
        replacements = placeholders.get(token)
        if replacements is None:
            raise ParseError(
                f"$.{key}: uses placeholder {token} but no values were provided"
            )

        for replacement in replacements:
            expanded_name = key.replace(token, replacement)
            if expanded_name in instructions:
                raise ParseError(
                    f"$.{key}: expanded instruction '{expanded_name}' collides with another instruction"
                )
            instructions[expanded_name] = InstructionSpec(
                name=instruction_name(expanded_name),
                args=base_spec.args,
                url=base_spec.url,
                implicit_reads=base_spec.implicit_reads,
                implicit_writes=base_spec.implicit_writes,
                stack_read=base_spec.stack_read,
                stack_write=base_spec.stack_write,
                value_pool=base_spec.value_pool,
                mxcsr=base_spec.mxcsr,
                avx=base_spec.avx,
                undefined_flags=base_spec.undefined_flags,
                control_flow=base_spec.control_flow,
                source_key=key,
            )

    return InstructionDatabase(
        schema=schema,
        placeholders=placeholders,
        instructions=instructions,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse x86 instruction metadata JSON files compatible with insn.schema.json"
    )
    parser.add_argument("json_file", type=Path, help="Path to instruction JSON file")
    parser.add_argument(
        "--no-expand",
        action="store_true",
        help="Keep templated instruction names as-is (do not expand $(...) placeholders)",
    )
    parser.add_argument(
        "--dump-json",
        action="store_true",
        help="Dump parsed instructions as JSON",
    )
    args = parser.parse_args()

    try:
        db = parse_instruction_json(args.json_file, expand_templates=not args.no_expand)
    except (OSError, json.JSONDecodeError, ParseError) as exc:
        print(f"error: {exc}")
        return 1

    print(f"Schema: {db.schema or '(none)'}")
    print(f"Placeholders: {', '.join(sorted(db.placeholders)) or '(none)'}")
    print(f"Instructions parsed: {len(db.instructions)}")

    if args.dump_json:
        payload = {
            "schema": db.schema,
            "placeholders": db.placeholders,
            "instructions": [
                asdict(spec) for _, spec in sorted(db.instructions.items())
            ],
        }
        print(json.dumps(payload, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
