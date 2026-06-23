import importlib.util
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from jinja2 import FileSystemLoader

from export.export_parquet import SCHEMAS, rows_to_arrow_table
from generator.insn_parser import parse_instruction_json
from generator.make_test_cases import (
    _build_concrete_cases,
    _build_initial_states,
    _format_instruction,
)


ROOT = Path(__file__).resolve().parent


def test_adc_rax_rbx_initial_state_has_no_rdx() -> None:
    db = parse_instruction_json(ROOT / "generator/data/insn.json", expand_templates=True)
    spec = db.instructions["ADC"]

    cases = _build_concrete_cases(
        spec.name,
        ["r/m64", "r64"],
        spec.implicit_reads,
        spec.implicit_writes,
    )
    adc_rax_rbx = next(
        case
        for case in cases
        if _format_instruction(spec.name, case.operands) == "adc rax, rbx"
    )

    state = _build_initial_states(adc_rax_rbx)[0]
    assert set(state) == {"rax", "rbx", "flag"}


def test_export_trims_final_state_to_initial_state_keys() -> None:
    table = rows_to_arrow_table(
        [
            {
                "test_case_id": 1,
                "state_index": 0,
                "instruction_id": 1,
                "instruction_name": "ADC",
                "opcode": "4811d8",
                "initial_states": json.dumps([{"rax": 0, "rbx": 0, "flag": 0}]),
                "exception_kind": None,
                "final_state": json.dumps(
                    {"rax": 0, "rbx": 0, "rdx": 0, "flag": 0}
                ),
            }
        ],
        SCHEMAS["test_results"],
    )

    final_state = json.loads(table.column("final_state")[0].as_py())
    assert set(final_state) == {"rax", "rbx", "flag"}


def test_public_mnemonic_next_link_uses_instruction_id(tmp_path, monkeypatch) -> None:
    write_export(tmp_path)
    client = public_client(tmp_path, monkeypatch)

    response = client.get("/mnemonics/1")
    assert response.status_code == 200
    assert b'href="/mnemonics/1?page=1"' in response.data

    next_response = client.get("/mnemonics/1?page=1")
    assert next_response.status_code == 200


def test_public_search_matches_instruction_text(tmp_path, monkeypatch) -> None:
    write_export(tmp_path)
    client = public_client(tmp_path, monkeypatch)

    response = client.get("/?q=adc%20rax")
    assert response.status_code == 200
    assert b'href="/mnemonics/1"' in response.data
    assert b"No mnemonics found" not in response.data


def test_public_search_script_is_allowed_by_csp(tmp_path, monkeypatch) -> None:
    write_export(tmp_path)
    client = public_client(tmp_path, monkeypatch)

    response = client.get("/")
    assert response.status_code == 200

    html = response.get_data(as_text=True)
    match = re.search(r"<script nonce=\"([^\"]+)\">", html)
    assert match is not None

    nonce = match.group(1)
    csp = response.headers["Content-Security-Policy"]
    assert f"script-src 'self' 'nonce-{nonce}'" in csp


def public_client(export_dir: Path, monkeypatch):
    monkeypatch.setenv("PARQUET_EXPORT_DIR", str(export_dir))

    public_dir = ROOT / "public"
    sys.path.insert(0, str(public_dir))
    try:
        sys.modules.pop("parquet", None)
        spec = importlib.util.spec_from_file_location(
            "public_web_regression", public_dir / "web.py"
        )
        assert spec is not None and spec.loader is not None
        public_web = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(public_web)
    finally:
        sys.path.remove(str(public_dir))

    public_web._db = None
    public_web.app.jinja_loader = FileSystemLoader(str(ROOT / "web/templates"))
    return public_web.app.test_client()


def write_export(export_dir: Path) -> None:
    instructions = rows_to_arrow_table(
        [
            {
                "instruction_id": 1,
                "name": "ADC",
                "url": "https://www.felixcloutier.com/x86/adc",
                "tags": [],
                "undefined_flags": [],
            }
        ],
        SCHEMAS["instructions"],
    )

    test_cases = rows_to_arrow_table(
        [
            {
                "test_case_id": test_case_id,
                "instruction": f"adc rax, rbx #{test_case_id}",
                "opcode": "4811d8",
                "instruction_id": 1,
                "instruction_name": "ADC",
                "initial_states": json.dumps([{"rax": 0, "rbx": 0, "flag": 0}]),
                "initial_state_count": 1,
            }
            for test_case_id in range(1, 52)
        ],
        SCHEMAS["test_cases"],
    )

    test_results = rows_to_arrow_table([], SCHEMAS["test_results"])

    pq.write_table(instructions, export_dir / "instructions.parquet")
    pq.write_table(test_cases, export_dir / "test_cases.parquet")
    pq.write_table(test_results, export_dir / "test_results.parquet")
