from pathlib import Path

from flask import (
    Flask,
    abort,
    g,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from db import (
    open_db,
    count_test_results,
    get_test_case,
    get_undefined_flags,
    count_states,
    get_states_page,
    list_mnemonics,
    count_mnemonics,
    get_mnemonic,
    list_test_cases_for_mnemonic,
    count_test_cases_for_mnemonic,
    search_for_autocomplete,
)

app = Flask(__name__, template_folder=Path(__file__).with_name("templates"))
PAGE_SIZE = 50


def get_db():
    if "db" not in g:
        g.db = open_db()
    return g.db


@app.teardown_appcontext
def close_db(_error=None):
    con = g.pop("db", None)
    if con is not None:
        con.close()


def query_int(
    name: str, default: int, *, minimum: int, maximum: int | None = None
) -> int:
    raw_value = request.args.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError:
        abort(400, description=f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        abort(400, description=f"{name} is out of range")
    return value


@app.template_filter("hex64")
def hex64(value):
    return f"0x{value % (2**64):016X}"


@app.template_filter("thousands")
def thousands(value):
    return f"{value:,}"


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/examples/test_unicorn_public_parquet.py")
def example_script():
    return send_from_directory(
        Path(__file__).parent.parent / "examples",
        "test_unicorn_public_parquet.py",
        mimetype="text/plain",
    )


@app.route("/")
def index():
    con = get_db()
    search = request.args.get("q", "").strip()
    avx_only = request.args.get("avx", "0") == "1"
    tag = "avx" if avx_only else ""
    mnemonics = list_mnemonics(con, search=search, tag=tag)
    total = count_mnemonics(con, search=search, tag=tag)
    results_count = count_test_results(con)
    return render_template(
        "index.html",
        mnemonics=mnemonics,
        total=total,
        results_count=results_count,
        search=search,
        avx_only=avx_only,
    )


@app.route("/mnemonics/<int:instruction_id>")
def mnemonic(instruction_id):
    con = get_db()
    instr = get_mnemonic(con, instruction_id)
    if instr is None:
        abort(404)
    page = query_int("page", 0, minimum=0)
    total = count_test_cases_for_mnemonic(con, instruction_id)
    cases = list_test_cases_for_mnemonic(
        con, instruction_id, limit=PAGE_SIZE, offset=page * PAGE_SIZE
    )
    return render_template(
        "mnemonic.html",
        instr=instr,
        cases=cases,
        total=total,
        page=page,
        page_size=PAGE_SIZE,
    )


@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    limit = query_int("limit", 10, minimum=1, maximum=25)
    results = search_for_autocomplete(get_db(), q, limit=limit)
    return jsonify(results)


@app.route("/test_cases/<int:tc_id>")
def test_case(tc_id):
    con = get_db()
    tc = get_test_case(con, tc_id)
    if tc is None:
        abort(404)
    flags = get_undefined_flags(con, tc["instruction_id"])
    page = query_int("page", 0, minimum=0)
    total_states = count_states(con, tc_id)
    reg_names, pivoted = get_states_page(
        con, tc_id, limit=PAGE_SIZE, offset=page * PAGE_SIZE
    )

    return render_template(
        "test_case.html",
        tc=tc,
        flags=flags,
        reg_names=reg_names,
        states=pivoted,
        total_states=total_states,
        page=page,
        page_size=PAGE_SIZE,
    )
