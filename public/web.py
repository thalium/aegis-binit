import secrets
from pathlib import Path, PurePath

from flask import (
    Flask,
    abort,
    g,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

from parquet import (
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
    get_export_dir,
    list_export_files,
)

app = Flask(__name__, template_folder=Path(__file__).with_name("templates"))
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024

PAGE_SIZE = 50
MAX_PAGE = 10_000
MAX_INDEX_RESULTS = 1_000

# One connection per gunicorn worker process. Workers are sync (one request
# at a time), so the connection is never used concurrently.
_db = None


@app.before_request
def set_csp_nonce():
    g.csp_nonce = secrets.token_urlsafe(16)


@app.context_processor
def inject_csp_nonce():
    return {"csp_nonce": getattr(g, "csp_nonce", "")}


def get_db():
    global _db
    if _db is None:
        _db = open_db()
    return _db


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        f"script-src 'self' 'nonce-{getattr(g, 'csp_nonce', '')}'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "frame-ancestors 'none'",
    )
    return response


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
    if value is None:
        return "—"
    return f"0x{value % (2**64):016X}"


@app.template_filter("thousands")
def thousands(value):
    if value is None:
        return "0"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/examples/test_unicorn_public_parquet.py")
def example_script():
    return send_from_directory(
        Path(__file__).parent / "examples",
        "test_unicorn_public_parquet.py",
        mimetype="text/plain",
        as_attachment=False,
        max_age=3600,
    )


@app.route("/paper.pdf")
def paper():
    return send_from_directory(
        Path(__file__).parent,
        "paper.pdf",
        mimetype="application/pdf",
        as_attachment=False,
        max_age=3600,
    )


@app.route("/")
def index():
    con = get_db()
    search = request.args.get("q", "").strip()
    avx_only = request.args.get("avx", "0") == "1"
    tag = "avx" if avx_only else ""

    mnemonics = list_mnemonics(con, search=search, tag=tag, limit=MAX_INDEX_RESULTS)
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

    page = query_int("page", 0, minimum=0, maximum=MAX_PAGE)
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
    page = query_int("page", 0, minimum=0, maximum=MAX_PAGE)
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


# ---------------------------------------------------------------------
# Public Parquet export routes
# ---------------------------------------------------------------------


@app.route("/data/")
def data_index():
    """
    Human/API-readable listing of public export files.
    """
    return jsonify(
        {
            "manifest": "/data/manifest.json",
            "files": {name: f"/data/{name}" for name in list_export_files()},
        }
    )


@app.route("/data/manifest.json")
def data_manifest():
    return send_from_directory(
        get_export_dir(),
        "manifest.json",
        mimetype="application/json",
        max_age=300,
    )


def is_safe_export_name(filename: str) -> bool:
    path = PurePath(filename)
    return (
        path.name == filename
        and ".." not in path.parts
        and filename in set(list_export_files()) | {"manifest.json"}
    )


@app.route("/data/<path:filename>")
def data_file(filename):
    """
    Serves:
      /data/instructions.parquet
      /data/test_cases.parquet
      /data/test_results.parquet

    Deliberately restrict this route to known export files.
    """
    if not is_safe_export_name(filename):
        abort(404)

    mimetype = (
        "application/vnd.apache.parquet" if filename.endswith(".parquet") else None
    )

    return send_from_directory(
        get_export_dir(),
        filename,
        mimetype=mimetype,
        as_attachment=False,
        max_age=3600,
    )


@app.route("/api/export")
def api_export():
    """
    Machine-readable export metadata.
    """
    return jsonify(
        {
            "base_url": "/data/",
            "manifest": "/data/manifest.json",
            "parquet": {
                "instructions": "/data/instructions.parquet",
                "test_cases": "/data/test_cases.parquet",
                "test_results": "/data/test_results.parquet",
            },
        }
    )


if __name__ == "__main__":
    app.run(debug=False)
