#!/usr/bin/env python3
"""Admit the first hardware-only MMX/x87 special-case expansion batch."""
from __future__ import annotations
import argparse, json, os, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
if __package__ is None: sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db import insert_instruction, insert_test_case, open_db
from generator.admit_x87_physical_cases import MMX_URL, X87_URL, _with_status_bits, physical_x87_states

@dataclass(frozen=True)
class Case:
    instruction: str; opcode: str; url: str; states: list[dict[str, Any]]

def states(*, c1: bool = False) -> list[dict[str, Any]]:
    base = physical_x87_states()
    return _with_status_bits(base, 1 << 9) if c1 else base

def cases() -> list[Case]:
    # Exact spellings/opcodes checked with qcode-dump; all retain TOP 0/3 and
    # canonical physical R-file inputs.  FLD constants deliberately push into
    # occupied slots, exercising masked stack-overflow behavior on hardware.
    return [
        Case("FSQRT", "d9fa", X87_URL, states(c1=True)),
        Case("FXTRACT", "d9f4", X87_URL, states(c1=True)),
        Case("FSCALE", "d9fd", X87_URL, states(c1=True)),
        Case("FPREM", "d9f8", X87_URL, states(c1=True)),
        Case("FPREM1", "d9f5", X87_URL, states(c1=True)),
        Case("PADDSB MM0, MM1",  "0fec c1".replace(" ", ""), MMX_URL, states()),
        Case("PSUBUSW MM0, MM1", "0fd9c1", MMX_URL, states()),
        Case("PMULLW MM0, MM1", "0fd5c1", MMX_URL, states()),
        Case("PSLLW MM0, 1", "0f71f001", MMX_URL, states()),
        Case("PACKSSWB MM0, MM1", "0f63c1", MMX_URL, states()),
        Case("PUNPCKHBW MM0, MM1", "0f68c1", MMX_URL, states()),
        Case("POR MM0, MM1", "0febc1", MMX_URL, states()),
        Case("PSUBW MM0, MM1", "0ff9c1", MMX_URL, states()),
        Case("PCMPEQB MM0, MM1", "0f74c1", MMX_URL, states()),
        Case("PUNPCKLBW MM0, MM1", "0f60c1", MMX_URL, states()),
        Case("FCHS", "d9e0", X87_URL, states(c1=True)),
        Case("FABS", "d9e1", X87_URL, states(c1=True)),
        Case("FTST", "d9e4", X87_URL, states(c1=True)),
        Case("FLD1", "d9e8", X87_URL, states(c1=True)),
        Case("FLDZ", "d9ee", X87_URL, states(c1=True)),
    ]

def insert(items: list[Case], dsn: str) -> list[int]:
    out=[]
    with open_db(dsn) as conn:
        old=dict(conn.execute("SELECT instruction, opcode FROM test_cases"))
        for case in items:
            if case.instruction in old:
                if old[case.instruction] != case.opcode: raise ValueError(case.instruction)
                continue
            iid=insert_instruction(conn, case.instruction.split()[0], case.url, [])
            out.append(insert_test_case(conn, case.instruction, case.opcode, iid, case.states))
        conn.commit()
    return out

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output",type=Path); p.add_argument("--insert",action="store_true"); p.add_argument("--dsn",default=os.environ.get("X86DB_DSN","postgresql://x86db:x86db@localhost:5432/x86db")); a=p.parse_args()
    items=cases(); rendered=[{"instruction":x.instruction,"opcode":x.opcode,"states":x.states} for x in items]
    if a.output: a.output.write_text(json.dumps(rendered,indent=2)+"\n")
    if a.insert: print("inserted IDs:",insert(items,a.dsn))
    elif not a.output: print(json.dumps(rendered,indent=2))
    return 0
if __name__ == "__main__": raise SystemExit(main())
