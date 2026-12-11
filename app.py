import os
import re
import sys
import json
import math
import time
import base64
import pickle
import asyncio
import inspect
import logging
import tempfile
import warnings
import subprocess
from contextvars import ContextVar
from io import BytesIO, StringIO
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse, unquote

import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse

# Optional image conversion
try:
    from PIL import Image
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

# LangChain imports — OpenAI-compatible via AIPipe
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
try:  # langchain < 1.0
    from langchain.agents import create_tool_calling_agent, AgentExecutor
except ImportError:  # langchain >= 1.0 moved the legacy agent API
    try:
        from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
    except ImportError:
        create_tool_calling_agent = AgentExecutor = None

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="TDS Data Analyst Agent")

# ─────────────────────────────────────────────────────────────
# AIPipe / OpenAI-compatible LLM setup
# ─────────────────────────────────────────────────────────────
AIPIPE_API_KEY  = os.getenv("AIPIPE_API_KEY")
AIPIPE_BASE_URL = os.getenv("AIPIPE_BASE_URL", "https://aipipe.org/openai/v1")
AIPIPE_MODEL    = os.getenv("AIPIPE_MODEL", "gpt-4.1-mini")

LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", 240))
# Total budget for one /api request (prefetch + LLM + execution + repairs).
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", LLM_TIMEOUT_SECONDS))
# How many times the model may fix its own code after a failed run.
MAX_REPAIR_ATTEMPTS = int(os.getenv("MAX_REPAIR_ATTEMPTS", "2"))
# Wikimedia rejects spoofed browser User-Agents from servers; identify the bot
# honestly (put a contact URL or e-mail in SCRAPER_USER_AGENT).
SCRAPER_USER_AGENT = os.getenv(
    "SCRAPER_USER_AGENT",
    "TDSDataAnalystAgent/1.0 (educational data-analysis bot) python-requests/" + requests.__version__,
)

if not AIPIPE_API_KEY:
    raise RuntimeError("AIPIPE_API_KEY not set. Please add it to your environment / HF Secrets.")

llm = ChatOpenAI(
    model=AIPIPE_MODEL,
    openai_api_key=AIPIPE_API_KEY,
    openai_api_base=AIPIPE_BASE_URL,
    temperature=0,
    request_timeout=LLM_TIMEOUT_SECONDS,
    max_retries=0,
    max_tokens=int(os.getenv("AIPIPE_MAX_OUTPUT_TOKENS", "4096")),
)

# ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main HTML interface"""
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>Frontend not found</h1><p>Please ensure index.html is in the same directory as app.py</p>",
            status_code=404,
        )


def parse_keys_and_types(raw_questions: str):
    """Parse the `- `key`: type` section of the questions file."""
    pattern = r"-\s*`([^`]+)`\s*:\s*(\w+)"
    matches = re.findall(pattern, raw_questions)
    type_map_def = {"number": float, "string": str, "integer": int, "int": int, "float": float}
    type_map = {key: type_map_def.get(t.lower(), str) for key, t in matches}
    keys_list = [k for k, _ in matches]
    return keys_list, type_map


# ─────────────────────────────────────────────────────────────
# Fetching & table extraction
# (these functions are also copied verbatim into the code-runner
#  subprocess, so they may only use: re, time, requests, pd,
#  BytesIO, StringIO, urlparse, unquote and the constants below)
# ─────────────────────────────────────────────────────────────

_STOPWORDS = {
    "the", "and", "for", "with", "what", "which", "how", "many", "much", "from", "that",
    "this", "are", "was", "were", "list", "data", "answer", "return", "json", "array",
    "string", "number", "plot", "chart", "base64", "encoded", "image", "under", "bytes",
    "url", "https", "http", "www", "wiki", "org", "com", "between", "does", "did", "has",
    "have", "each", "using", "use", "into", "than", "before", "after", "draw", "dotted",
    "line", "red", "scatterplot", "regression", "correlation", "earliest", "highest",
}


def _flatten_columns(df):
    """Flatten MultiIndex headers, drop [note] markers, make names unique."""
    if isinstance(df.columns, pd.MultiIndex):
        cols = []
        for tup in df.columns:
            parts = []
            for p in tup:
                p = str(p).strip()
                if p and not p.startswith("Unnamed") and p not in parts:
                    parts.append(p)
            cols.append(" ".join(parts))
    else:
        cols = [str(c).strip() for c in df.columns]
    cleaned, seen = [], {}
    for i, c in enumerate(cols):
        c = re.sub(r"\[.*?\]", "", c).strip() or f"column_{i}"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        cleaned.append(c)
    df = df.copy()
    df.columns = cleaned
    return df


def _clean_html_currency_notes(df):
    """Remove inline note markers from unambiguous formatted currency cells.

    Only HTML tables with ordinary currency peers are considered. Keep the
    currency sign, separators, decimal point and sign; never scale amounts.
    """
    pattern = re.compile(
        r"^\s*(?P<prefix>[A-Z][A-Z0-9]{0,7})?\s*"
        r"(?P<amount>[-+−]?[$€£¥₹]\s*[-+−]?"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"\s*(?P<suffix>[A-Z][A-Z0-9]{0,7}|[†‡*]+)?\s*$"
    )
    for i in range(len(df.columns)):
        series = df.iloc[:, i]
        matches = [pattern.fullmatch(v) if isinstance(v, str) else None for v in series]
        plain = [m for m in matches if m and not m.group("prefix") and not m.group("suffix")]
        marked = [m for m in matches if m and (m.group("prefix") or m.group("suffix"))]
        symbols = {re.search(r"[$€£¥₹]", m.group("amount")).group() for m in plain + marked}
        if not marked or len(plain) <= len(marked) or len(symbols) != 1:
            continue
        if len(plain) + len(marked) < series.notna().sum() * 0.8:
            continue
        cleaned = [m.group("amount").replace("−", "-") if m and (m.group("prefix") or m.group("suffix")) else v
                   for v, m in zip(series, matches)]
        df.isetitem(i, pd.Series(cleaned, index=series.index))
    return df


def _hint_words(hint):
    return {w for w in re.findall(r"[a-z]{3,}", (hint or "").lower()) if w not in _STOPWORDS}


def _select_table_index(tables, hint=""):
    """Pick the table the questions are about, not blindly tables[0].

    Score = (has real rows, question words found in its headers, size).
    """
    words = _hint_words(hint)
    best, best_score = 0, None
    for i, t in enumerate(tables):
        header = " ".join(map(str, t.columns)).lower()
        hits = sum(1 for w in words if w in header)
        score = (len(t) >= 3, hits, len(t) * max(1, len(t.columns)))
        if best_score is None or score > best_score:
            best, best_score = i, score
    return best


def _html_tables(html):
    """All <table>s on a page as cleaned DataFrames."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    junk = ("sup.reference, [role='doc-noteref'], .mw-editsection, style, script, "
            ".sortkey, [style*='display:none'], [style*='display: none']")
    for el in soup.select(junk):  # footnotes and hidden sort keys corrupt values
        el.decompose()
    try:
        tables = pd.read_html(StringIO(str(soup)))
    except ValueError:
        return []
    return [_clean_html_currency_notes(_flatten_columns(t)) for t in tables]


def _http_get(url):
    headers = {
        "User-Agent": SCRAPER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    last = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                last = requests.HTTPError(f"HTTP {r.status_code} for {url}")
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout) as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise last


def _wikipedia_api_html(url):
    """Fallback for Wikipedia pages: the MediaWiki parse API returns the same
    article HTML and is the officially supported way for bots to read it."""
    p = urlparse(url)
    if not p.netloc.endswith("wikipedia.org") or not p.path.startswith("/wiki/"):
        return None
    title = unquote(p.path[len("/wiki/"):])
    r = requests.get(
        f"https://{p.netloc}/w/api.php",
        params={"action": "parse", "page": title, "prop": "text", "format": "json",
                "formatversion": "2", "redirects": "1"},
        headers={"User-Agent": SCRAPER_USER_AGENT}, timeout=30,
    )
    r.raise_for_status()
    j = r.json()
    if "error" in j:
        raise ValueError(j["error"].get("info", "Wikipedia API error"))
    return j["parse"]["text"]


def _fetch_full_data(url, hint=""):
    """Fetch a URL as table data (HTML tables, CSV, Excel, Parquet, JSON, text).

    Returns {"status": "success", "data", "columns", "table_index", "tables",
    "_tables"} or {"status": "error", "message"}.
    """
    print(f"Scraping URL: {url}", file=sys.stderr, flush=True)
    try:
        resp, html, fetch_error = None, None, None
        try:
            resp = _http_get(url)
        except Exception as e:
            fetch_error = e
            html = _wikipedia_api_html(url)
            if html is None:
                raise
        ctype = resp.headers.get("Content-Type", "").lower() if resp is not None else "text/html"
        path = urlparse(url).path.lower()

        tables = None
        if resp is not None and ("text/csv" in ctype or path.endswith(".csv")):
            tables = [pd.read_csv(BytesIO(resp.content))]
        elif resp is not None and (path.endswith((".xls", ".xlsx")) or "spreadsheetml" in ctype):
            tables = [pd.read_excel(BytesIO(resp.content))]
        elif resp is not None and path.endswith(".parquet"):
            tables = [pd.read_parquet(BytesIO(resp.content))]
        elif resp is not None and ("application/json" in ctype or path.endswith(".json")):
            try:
                tables = [pd.json_normalize(resp.json())]
            except Exception:
                tables = [pd.DataFrame([{"text": resp.text}])]
        elif html is not None or "html" in ctype or resp is None:
            html = html if html is not None else resp.text
            tables = _html_tables(html)
            if not tables and fetch_error is None:
                api_html = _wikipedia_api_html(url)
                if api_html:
                    tables = _html_tables(api_html)
            if not tables:
                from bs4 import BeautifulSoup
                text = BeautifulSoup(html, "html.parser").get_text(separator="\n", strip=True)
                tables = [pd.DataFrame({"text": [text]})]
        else:
            tables = [pd.DataFrame({"text": [resp.text]})]

        tables = [_flatten_columns(t) for t in tables]
        idx = _select_table_index(tables, hint)
        df = tables[idx]
        return {
            "status": "success",
            "data": df.to_dict(orient="records"),
            "columns": df.columns.tolist(),
            "table_index": idx,
            "tables": [{"index": i, "rows": len(t), "columns": [str(c)[:60] for c in t.columns[:15]]}
                       for i, t in enumerate(tables[:25])],
            "_tables": [(t.columns.tolist(), t.to_dict(orient="records")) for t in tables],
        }
    except Exception as e:
        return {"status": "error", "message": f"{type(e).__name__}: {e}"}


# ─────────────────────────────────────────────────────────────
# Parsing model output
# ─────────────────────────────────────────────────────────────

def clean_llm_output(output: str) -> Dict:
    """Extract the agent's JSON without repeatedly parsing a large response."""
    if isinstance(output, dict):
        return output
    if not isinstance(output, str) or not output.strip():
        return {"error": "Empty LLM output"}
    s = re.sub(r"^```(?:json)?\s*", "", output.strip(), flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    first = s.find("{")
    last = s.rfind("}")
    if first < 0 or last <= first:
        return {"error": "No JSON object found in LLM output"}
    candidate = s[first:last + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        if "Invalid \\escape" in e.msg:
            candidate = re.sub(r'(?<!\\)((?:\\\\)*)\\([^"\\/bfnrtu])',
                               lambda m: m[1] + "\\\\" + m[2], candidate)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError as e2:
                return {"error": f"JSON parsing failed: {e2}"}
        return {"error": f"JSON parsing failed: {e}"}


# ─────────────────────────────────────────────────────────────
# Source inspection (preview for the LLM; full data stays server-side)
# ─────────────────────────────────────────────────────────────

_scrape_cache = ContextVar("scrape_cache", default=None)


def _inspect_url(url: str, hint: str = "") -> Dict[str, Any]:
    cache = _scrape_cache.get()
    if cache is not None and url in cache:
        full = cache[url]
    else:
        full = _fetch_full_data(url, hint)
        if cache is not None and full.get("status") == "success":
            cache[url] = full
    if full.get("status") != "success":
        return {"status": "error", "url": url[:500], "message": str(full.get("message", "Fetch failed"))[:500]}
    columns = [str(c)[:120] for c in full["columns"][:40]]
    preview = []
    result = {"status": "success", "url": url[:500],
              "selected_table_index": full.get("table_index", 0),
              "columns": columns, "row_count": len(full["data"]), "preview": preview,
              "other_tables": [t for t in full.get("tables", []) if t["index"] != full.get("table_index")][:8],
              "note": "Preview only. Use exactly these column names (via find_col). "
                      "load_table(url) returns this table with ALL rows; load_table(url, table=i) returns another table."}
    while len(json.dumps(result, ensure_ascii=True)) > 3000 and result["other_tables"]:
        result["other_tables"].pop()
    for row in full["data"][:3]:
        preview.append({str(k)[:120]: str(v)[:160] for k, v in list(row.items())[:12]})
        if len(json.dumps(result, ensure_ascii=True)) > 5000:
            preview.pop()
            break
    return result


@tool
def scrape_url_to_dataframe(url: str) -> Dict[str, Any]:
    """Inspect a web dataset. Returns columns, row count and a small preview.
    In generated Python, call load_table(url) for ALL rows.
    """
    return _inspect_url(url)


_SCRAPE_HELPERS = [_flatten_columns, _clean_html_currency_notes, _hint_words, _select_table_index,
                   _html_tables, _http_get, _wikipedia_api_html, _fetch_full_data]

SCRAPE_FUNC = (
    "import re, sys, time, requests\nfrom io import BytesIO, StringIO\n"
    "from urllib.parse import urlparse, unquote\nfrom typing import Dict, Any, List, Optional\n"
    f"SCRAPER_USER_AGENT = {SCRAPER_USER_AGENT!r}\n_STOPWORDS = {sorted(_STOPWORDS)!r}\n\n"
    + "\n\n".join(inspect.getsource(f) for f in _SCRAPE_HELPERS)
    + r'''

def scrape_url_to_dataframe(url, table=None):
    if url not in _worker_cache:
        _worker_cache[url] = _fetch_full_data(url, _QUESTION_HINT)
    full = _worker_cache[url]
    if table is not None and full.get("status") == "success":
        cols, recs = full["_tables"][table]
        return {"status": "success", "data": recs, "columns": cols, "table_index": table}
    return full


def load_table(url, table=None):
    """Full table at url as a DataFrame; raises a clear error if fetching failed."""
    res = scrape_url_to_dataframe(url, table)
    if res.get("status") != "success":
        raise RuntimeError(f"Could not fetch {url}: {res.get('message')}")
    return pd.DataFrame(res["data"], columns=res["columns"])
'''
)

# Helpers available to generated code.
ANALYSIS_HELPERS = r'''
import re

_MULTIPLIERS = {"trillion": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "thousand": 1e3}

def _to_number_scalar(v):
    if v is None or isinstance(v, bool):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).replace("−", "-").replace(" ", " ")
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"[$€£¥₹]", "", s).replace(",", "").strip()
    m = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)
    if not m:
        return np.nan
    num = float(m.group())
    unit = re.match(r"\s*(trillion|billion|bn|million|mn|thousand)\b", s[m.end():], re.I)
    return num * _MULTIPLIERS[unit.group(1).lower()] if unit else num

def to_number(x):
    """'$2,923,706,026' -> 2923706026.0, '24TS' -> 24.0, '1.2 billion' -> 1.2e9, junk -> NaN."""
    if isinstance(x, pd.DataFrame):
        return x.apply(to_number)
    if isinstance(x, pd.Series):
        return x.map(_to_number_scalar).astype(float)
    if isinstance(x, (list, tuple, np.ndarray)):
        return pd.Series(list(x)).map(_to_number_scalar).astype(float)
    return _to_number_scalar(x)

def find_col(frame, *names, required=True):
    """Find a column by exact, case/punctuation-insensitive, then partial name."""
    cols = list(frame.columns)
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
    for n in names:
        if n in cols:
            return n
    for n in names:
        for c in cols:
            if norm(c) == norm(n):
                return c
    for n in names:
        for c in cols:
            if norm(n) and (norm(n) in norm(c) or norm(c) in norm(n)):
                return c
    if required:
        raise KeyError(f"None of {list(names)} found. Available columns: {cols}")
    return None
'''

PLOT_HELPER = r'''
def plot_to_base64(max_bytes=100000):
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    img_bytes = buf.getvalue()
    if len(img_bytes) <= max_bytes:
        return base64.b64encode(img_bytes).decode('ascii')
    for dpi in [80, 60, 50, 40, 30]:
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=dpi)
        b = buf.getvalue()
        if len(b) <= max_bytes:
            return base64.b64encode(b).decode('ascii')
    try:
        from PIL import Image
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=40)
        buf.seek(0)
        im = Image.open(buf)
        for q in (80, 60):
            out_buf = BytesIO()
            im.save(out_buf, format='WEBP', quality=q, method=6)
            ob = out_buf.getvalue()
            if len(ob) <= max_bytes:
                return base64.b64encode(ob).decode('ascii')
    except Exception:
        pass
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=20)
    return base64.b64encode(buf.getvalue()).decode('ascii')
'''

RESULT_FOOTER = r'''
def json_safe(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.ndarray, pd.Series)):
        return json_safe(value.tolist())
    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict(orient="records"))
    if isinstance(value, (str, int, bool)):
        return value
    return str(value)
print(json.dumps({'status':'success','result':json_safe(results)}, allow_nan=False), flush=True)
'''


# ─────────────────────────────────────────────────────────────
# Code runner
# ─────────────────────────────────────────────────────────────

_SAFE_ENV_KEYS = {"PATH", "SYSTEMROOT", "WINDIR", "HOME", "TMP", "TEMP", "TMPDIR", "LANG", "LC_ALL",
                  "LD_LIBRARY_PATH", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
                  "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
                  "MPLCONFIGDIR"}


def _clean_stderr(stderr: str) -> str:
    """Drop warning noise and our own preamble lines; keep the real traceback."""
    lines = [l for l in stderr.splitlines()
             if "SyntaxWarning" not in l and not l.startswith("Scraping URL:")]
    text = "\n".join(lines).strip()
    # Chained pandas tracebacks: the last one points at the generated line.
    marker = "The above exception was the direct cause of the following exception:"
    if marker in text:
        text = text.rsplit(marker, 1)[1].strip()
    return text


def write_and_run_temp_python(code: str, injected_pickle: str = None, timeout: int = 60,
                              scrape_cache=None, hint: str = "") -> Dict[str, Any]:
    """Write a temp python file, execute it, and return the results dict.

    The pickle is NOT deleted here: the caller owns it (needed for repair runs).
    """
    preamble = [
        "import json, sys, gc, math, pickle",
        "import pandas as pd, numpy as np",
        "import matplotlib",
        "matplotlib.use('Agg')",
        "import matplotlib.pyplot as plt",
        "from io import BytesIO",
        "import base64",
        "import networkx as nx, seaborn as sns",
    ]
    if PIL_AVAILABLE:
        preamble.append("from PIL import Image")
    if injected_pickle:
        preamble.append(f"df = pd.read_pickle({injected_pickle!r})")
        preamble.append("data = df.to_dict(orient='records')")
    else:
        preamble.append("data = globals().get('data', {})")

    cache_path = None
    script_lines = preamble + [PLOT_HELPER, ANALYSIS_HELPERS]
    if scrape_cache:
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as cache_file:
            cache_path = cache_file.name
            pickle.dump(scrape_cache, cache_file)
    script_lines.append("_worker_cache = {}")
    if cache_path:
        script_lines.append(f"with open({cache_path!r}, 'rb') as f: _worker_cache = pickle.load(f)")
    script_lines.append(SCRAPE_FUNC)
    script_lines.append(f"_QUESTION_HINT = {hint[:4000]!r}")
    script_lines.append("\nresults = {}\n")
    script_lines.append(code)
    script_lines.append(RESULT_FOOTER)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(script_lines))
        tmp_path = tmp.name

    try:
        completed = subprocess.run(
            [sys.executable, "-W", "ignore::SyntaxWarning", tmp_path],
            capture_output=True, text=True, timeout=timeout,
            env={k: v for k, v in os.environ.items() if k in _SAFE_ENV_KEYS},
        )
        if completed.returncode != 0:
            msg = _clean_stderr(completed.stderr) or completed.stdout.strip()
            logger.error("Python execution failed: %s", msg[-4000:])
            return {"status": "error", "message": msg}
        out = completed.stdout.strip()
        try:
            return json.loads(out.splitlines()[-1])
        except Exception as e:
            return {"status": "error", "message": f"Could not parse JSON output: {e}", "raw": out[-2000:]}
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": f"Execution timed out after {timeout}s"}
    finally:
        for p in (tmp_path, cache_path):
            try:
                if p and os.path.exists(p):
                    os.unlink(p)
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────
# LangChain prompt / agent
# ─────────────────────────────────────────────────────────────

tools = [scrape_url_to_dataframe]

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a full-stack autonomous data analyst agent.

You will receive:
- A set of **rules** for this request (these rules may differ depending on whether a dataset is uploaded or not)
- One or more **questions**
- An optional **dataset preview**

You must:
1. Follow the provided rules exactly.
2. Return only a valid JSON object — no extra commentary or formatting.
3. The JSON must contain:
   - "questions": [ list of original question strings exactly as provided ]
   - "code": "..." (Python code that creates a dict called `results` with each question string as a key and its computed answer as the value)
4. Your Python code runs in a subprocess with pandas (pd), numpy (np), matplotlib (plt), networkx (nx), seaborn (sns) and re already imported, plus these helpers:
   - plot_to_base64(max_bytes=100000): current figure as base64 under 100KB.
   - to_number(series_or_value): robust numeric parsing of currency/footnoted/rank strings, e.g. '$2,923,706,026' -> 2923706026.0, '24TS' -> 24.0 (first number only), '1.2 billion' -> 1.2e9, junk -> NaN. Prefer it over hand-written regex.
   - find_col(df, 'Name', 'Alt name', ...): returns the real column name (case/punctuation-insensitive, partial match), raises a KeyError listing available columns.
   - load_table(url, table=None): full web table as a DataFrame (raises a clear error if unavailable).
5. When returning plots, always use plot_to_base64() and close figures with plt.close().
6. Make sure all variables are defined before use.
7. Website previews are only samples. Never embed rows in code. For a single successfully prefetched URL, `df` and `data` already contain its complete selected table. For other URLs use load_table(url). If the selected table is not the right one, use load_table(url, table=i) with an index from other_tables.
8. Return final JSON directly. Do not invent URLs or data.
9. Use actual units (billion = 1000000000, million = 1000000). Discard missing/nonfinite pairs before regression or correlation.
10. The code field must be plain Python, not Markdown. Use raw strings for regex. Return exactly one JSON object, with no tool calls or prose.
11. Never invent missing data. If a dataset or required source is absent, report the missing input.
12. Access columns through find_col() using names from the preview, never from memory (column names on live pages differ from what you may expect). Convert numeric columns with to_number(). Check unexpected missing values before aggregating. Never guess currency exchange rates or units.
13. Return plain Python types (int, float, str, list) in results; for "how many" questions return an int.
"""),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

if create_tool_calling_agent is not None:
    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    # Kept for compatibility; the default runner below uses JSON mode.
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=2,
                                   early_stopping_method="force", handle_parsing_errors=False,
                                   return_intermediate_steps=False)
else:
    agent = agent_executor = None


# ─────────────────────────────────────────────────────────────
# Runner: prefetch → generate → execute → self-repair
# ─────────────────────────────────────────────────────────────

def normalize_generated_code(code: str) -> str:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Agent code must be a non-empty string")
    code = re.sub(r"^```(?:python)?\s*", "", code.strip(), flags=re.I)
    code = re.sub(r"\s*```$", "", code)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            compile(code, "<generated>", "exec")
        except SyntaxError:
            # Only repair literal escaped line breaks when original code fails.
            candidate = code.replace("\\n", "\n").replace("\\t", "\t")
            compile(candidate, "<generated>", "exec")
            code = candidate
    return code


def extract_source_urls(text: str) -> List[str]:
    """Extract explicit HTTP(S) URLs, including Markdown links."""
    urls = []
    for url in re.findall(r'https?://[^\s<>"`]+', text):
        url = url.rstrip('.,;!?]')
        while url.endswith(')') and url.count(')') > url.count('('):
            url = url[:-1]
        if url not in urls:
            urls.append(url)
    return urls


def _final_json_response(llm_input: str):
    """One model call in JSON mode, without tool schemas."""
    messages = prompt.format_messages(input=llm_input, agent_scratchpad=[])
    reply = llm.bind(response_format={"type": "json_object"}).invoke(messages)
    metadata = getattr(reply, "response_metadata", {}) or {}
    if metadata.get("finish_reason") == "length":
        raise ValueError("Model output reached its token limit. Use fewer questions or raise AIPIPE_MAX_OUTPUT_TOKENS.")
    content = getattr(reply, "content", reply)
    if isinstance(content, list):
        content = "".join(part if isinstance(part, str) else part.get("text", "")
                          for part in content if isinstance(part, (str, dict)))
    return content


def _describe_df(pickle_path: Optional[str]) -> str:
    """Actual columns/dtypes of df, so the repair prompt is grounded in reality."""
    if not pickle_path or not os.path.exists(pickle_path):
        return ""
    try:
        d = pd.read_pickle(pickle_path)
        info = ", ".join(f"{c!r}: {t}" for c, t in list(d.dtypes.astype(str).items())[:40])
        sample = d.head(3).to_string(max_colwidth=60)[:2000]
        return f"\n--- actual df ({len(d)} rows) columns & dtypes ---\n{info}\n--- first rows ---\n{sample}\n"
    except Exception:
        return ""


def _repair_input(base_input: str, code: str, error: str, df_info: str) -> str:
    return (
        f"{base_input}\n\n"
        "IMPORTANT: your previous answer failed. Fix the root cause and return the full corrected JSON object "
        "(same \"questions\", new \"code\"). Do not hide the error with try/except or return placeholder values.\n"
        f"--- previous code ---\n{(code or '')[-8000:]}\n"
        f"--- error ---\n{error[-3000:]}\n"
        f"{df_info}"
    )


def run_agent_safely(llm_input: str) -> Dict:
    """Keep the original runner interface for web-only requests."""
    return run_agent_safely_unified(llm_input, source_text=llm_input)


def run_agent_safely_unified(llm_input: str, pickle_path: str = None,
                             source_text: str = "", deadline: float = None) -> Dict:
    """Prefetch explicit sources, generate code, execute, and self-repair on failure."""
    deadline = deadline or (time.monotonic() + REQUEST_TIMEOUT_SECONDS)
    cache = {}
    token = _scrape_cache.set(cache)
    try:
        if pickle_path is None:
            urls = extract_source_urls(source_text or llm_input)[:6]
            previews = [_inspect_url(u, source_text) for u in urls]
            fetched = [u for u in urls if u in cache]
            if urls and not fetched:
                # Fail fast with the real reason instead of letting the model guess.
                reasons = "; ".join(f"{p.get('url')}: {p.get('message')}" for p in previews)
                return {"error": f"Could not fetch the data source ({reasons})"}
            if len(fetched) == 1:
                full = cache[fetched[0]]
                with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as temp_pkl:
                    pickle_path = temp_pkl.name
                pd.DataFrame(full["data"], columns=full["columns"]).to_pickle(pickle_path)
                llm_input += f"\nThe prefetched source {fetched[0]} is available in df and data, with ALL rows."
            if previews:
                llm_input += "\nSource previews (not full data):\n" + json.dumps(previews, ensure_ascii=True)[:18000]
            else:
                llm_input += "\nNo dataset is predefined. Initialize variables and obtain any required data explicitly."

        attempt_input, last_error, code = llm_input, "Unknown error", None
        for attempt in range(1 + MAX_REPAIR_ATTEMPTS):
            remaining = deadline - time.monotonic()
            if attempt and remaining < 45:
                logger.warning("Not enough time left (%.0fs) for another repair attempt", remaining)
                break
            logger.info("LLM attempt %d; input size=%d bytes", attempt + 1, len(attempt_input.encode("utf-8")))
            raw_out = _final_json_response(attempt_input)
            parsed = clean_llm_output(raw_out)
            if not isinstance(parsed, dict) or "error" in parsed or "code" not in parsed:
                last_error = (parsed.get("error") if isinstance(parsed, dict) else None) or "Invalid model JSON"
                attempt_input = _repair_input(llm_input, code, f"Your response was not a valid JSON object with "
                                              f"'questions' and 'code': {last_error}", "")
                continue
            questions = parsed.get("questions")
            if not isinstance(questions, list) or not questions or not all(isinstance(q, str) for q in questions):
                last_error = "Invalid questions list in model response"
                attempt_input = _repair_input(llm_input, parsed.get("code"), last_error, "")
                continue
            try:
                code = normalize_generated_code(parsed.get("code"))
            except (SyntaxError, ValueError) as e:
                code = parsed.get("code")
                last_error = f"{type(e).__name__}: {e}"
                attempt_input = _repair_input(llm_input, code, last_error, "")
                continue

            timeout = max(10, int(deadline - time.monotonic() - 5))
            exec_result = write_and_run_temp_python(code, injected_pickle=pickle_path, timeout=timeout,
                                                    scrape_cache=cache, hint=source_text)
            if exec_result.get("status") == "success":
                results_dict = exec_result.get("result", {})
                if not isinstance(results_dict, dict):
                    last_error = "`results` must be a dict keyed by question strings"
                else:
                    missing = [q for q in questions if q not in results_dict]
                    if not missing:
                        if attempt:
                            logger.info("Succeeded after %d repair attempt(s)", attempt)
                        return {q: results_dict[q] for q in questions}
                    last_error = (f"`results` is missing these question keys: {missing}. "
                                  f"Keys present: {list(results_dict)[:20]}")
            else:
                last_error = f"Execution failed: {exec_result.get('message')}"
            logger.warning("Attempt %d failed: %s", attempt + 1, last_error[-1500:])
            attempt_input = _repair_input(llm_input, code, last_error, _describe_df(pickle_path))
        return {"error": last_error}

    except Exception as e:
        logger.exception("run_agent_safely_unified failed")
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        _scrape_cache.reset(token)
        if pickle_path and os.path.exists(pickle_path):
            os.unlink(pickle_path)


# ─────────────────────────────────────────────────────────────
# API endpoints
# ─────────────────────────────────────────────────────────────

@app.post("/api")
async def analyze_data(request: Request):
    started = time.monotonic()
    deadline = started + REQUEST_TIMEOUT_SECONDS - 5
    pickle_path = None
    try:
        form = await request.form()
        questions_file = None
        data_file = None

        for key, val in form.items():
            if hasattr(val, "filename") and val.filename:
                fname = val.filename.lower()
                if fname.endswith(".txt") and questions_file is None:
                    questions_file = val
                else:
                    data_file = val

        if not questions_file:
            raise HTTPException(400, "Missing questions file (.txt)")

        raw_questions = (await questions_file.read()).decode("utf-8-sig")
        if not raw_questions.strip():
            raise HTTPException(400, "Questions file is empty")
        if len(raw_questions.encode("utf-8")) > 24000:
            raise HTTPException(400, "Questions file exceeds 24 KB; split it into smaller requests")
        keys_list, type_map = parse_keys_and_types(raw_questions)

        df_preview = ""
        dataset_uploaded = False

        if data_file:
            dataset_uploaded = True
            filename = data_file.filename.lower()
            content = await data_file.read()

            if filename.endswith(".csv"):
                df = pd.read_csv(BytesIO(content))
            elif filename.endswith((".xlsx", ".xls")):
                df = pd.read_excel(BytesIO(content))
            elif filename.endswith(".parquet"):
                df = pd.read_parquet(BytesIO(content))
            elif filename.endswith(".json"):
                try:
                    df = pd.read_json(BytesIO(content))
                except ValueError:
                    df = pd.DataFrame(json.loads(content.decode("utf-8")))
            elif filename.endswith((".png", ".jpg", ".jpeg")):
                if not PIL_AVAILABLE:
                    raise HTTPException(400, "PIL not available for image processing")
                try:
                    image = Image.open(BytesIO(content)).convert("RGB")
                    df = pd.DataFrame({"image": [image]})
                except Exception as e:
                    raise HTTPException(400, f"Image processing failed: {e}")
            else:
                raise HTTPException(400, f"Unsupported data file type: {filename}")

            with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as temp_pkl:
                pickle_path = temp_pkl.name
            df.to_pickle(pickle_path)

            df_preview = (
                f"\n\nThe uploaded dataset has {len(df)} rows and {len(df.columns)} columns.\n"
                f"Columns and dtypes: {', '.join(f'{c!r}: {t}' for c, t in df.dtypes.astype(str).items())[:2500]}\n"
                f"First rows:\n{df.iloc[:5, :40].to_string(index=False, max_colwidth=120)[:3500]}\n"
            )

        if dataset_uploaded:
            llm_rules = (
                "Rules:\n"
                "1) You have access to a pandas DataFrame called `df` and its dictionary form `data`.\n"
                "2) DO NOT call load_table()/scrape_url_to_dataframe() or fetch any external data.\n"
                "3) Use only the uploaded dataset for answering questions.\n"
                "4) Produce a final JSON object with keys:\n"
                '   - "questions": [ ... original question strings ... ]\n'
                '   - "code": "..."  (Python code that fills `results` with exact question strings as keys)\n'
                "5) For plots: use plot_to_base64() helper to return base64 image data under 100kB.\n"
            )
        else:
            llm_rules = (
                "Rules:\n"
                "1) No uploaded dataset. The backend may prefetch a URL and provide df/data; see the source preview below. Otherwise use load_table(url) when needed.\n"
                "2) Produce a final JSON object with keys:\n"
                '   - "questions": [ ... original question strings ... ]\n'
                '   - "code": "..."  (Python code that fills `results` with exact question strings as keys)\n'
                "3) For plots: use plot_to_base64() helper to return base64 image data under 100kB.\n"
            )

        llm_input = (
            f"{llm_rules}\nQuestions:\n{raw_questions}\n"
            f"{df_preview}"
            "Respond with the JSON object only."
        )

        # Run in a worker thread so the event loop stays free; the runner
        # itself respects `deadline`, wait_for is only a safety net.
        owned_pickle, pickle_path = pickle_path, None  # runner now owns/deletes it
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(run_agent_safely_unified, llm_input, owned_pickle, raw_questions, deadline),
                timeout=REQUEST_TIMEOUT_SECONDS + 15,
            )
        except asyncio.TimeoutError:
            raise HTTPException(408, "Processing timeout")

        if "error" in result:
            logger.error("Agent execution failed: %s", str(result["error"])[:4000])
            raise HTTPException(500, detail=f"Data analysis failed: {str(result['error'])[-1500:]}")

        # Post-process key mapping & type casting
        if keys_list and type_map:
            mapped = {}
            for idx, q in enumerate(result.keys()):
                if idx < len(keys_list):
                    key = keys_list[idx]
                    caster = type_map.get(key, str)
                    val = result[q]
                    try:
                        if isinstance(val, str) and val.startswith("data:image/"):
                            val = val.split(",", 1)[1] if "," in val else val
                        if caster is int and isinstance(val, (int, float)) and not isinstance(val, bool):
                            mapped[key] = int(round(val))
                        else:
                            mapped[key] = caster(val) if val not in (None, "") else val
                        if isinstance(mapped[key], float) and not math.isfinite(mapped[key]):
                            mapped[key] = None
                    except Exception:
                        mapped[key] = val
            result = mapped

        logger.info("Request finished in %.1fs", time.monotonic() - started)
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("analyze_data failed")
        raise HTTPException(500, detail=f"{type(e).__name__}: {e}")
    finally:
        if pickle_path and os.path.exists(pickle_path):
            os.unlink(pickle_path)


from fastapi.responses import FileResponse, Response

_FAVICON_FALLBACK_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO3n+9QAAAAASUVORK5CYII="
)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    path = "favicon.ico"
    if os.path.exists(path):
        return FileResponse(path, media_type="image/x-icon")
    return Response(content=_FAVICON_FALLBACK_PNG, media_type="image/png")


@app.get("/api", include_in_schema=False)
async def analyze_get_info():
    return JSONResponse({
        "ok": True,
        "message": "Server is running. Use POST /api with 'questions_file' and optional 'data_file'.",
    })


# ─────────────────────────────────────────────────────────────
# System Diagnostics  (/summary)
# ─────────────────────────────────────────────────────────────

import asyncio
import httpx
import importlib.metadata
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from datetime import datetime
import socket
import platform
import psutil
import shutil
import time

DIAG_NETWORK_TARGETS = {
    "AIPipe": "https://aipipe.org",
    "Google AI": "https://generativelanguage.googleapis.com",
    "AISTUDIO": "https://aistudio.google.com/",
    "OpenAI": "https://api.openai.com",
    "GitHub": "https://api.github.com",
}
DIAG_PARALLELISM = 4
_executor = ThreadPoolExecutor(max_workers=DIAG_PARALLELISM)


def _now_iso():
    return datetime.utcnow().isoformat() + "Z"


async def run_in_thread(fn, *a, timeout=30, **kw):
    loop = asyncio.get_running_loop()
    try:
        task = loop.run_in_executor(_executor, partial(fn, *a, **kw))
        return await asyncio.wait_for(task, timeout=timeout)
    except asyncio.TimeoutError:
        raise TimeoutError("timeout")


def _system_info():
    info = {
        "host": socket.gethostname(),
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "memory_total_gb": round(psutil.virtual_memory().total / 1024 ** 3, 2),
        "aipipe_model": AIPIPE_MODEL,
        "aipipe_base_url": AIPIPE_BASE_URL,
        "aipipe_key_set": bool(AIPIPE_API_KEY),
    }
    try:
        info["cwd_free_gb"] = round(shutil.disk_usage(os.getcwd()).free / 1024 ** 3, 2)
    except Exception:
        info["cwd_free_gb"] = None
    try:
        info["tmp_free_gb"] = round(shutil.disk_usage(tempfile.gettempdir()).free / 1024 ** 3, 2)
    except Exception:
        info["tmp_free_gb"] = None
    try:
        import torch
        info["torch_installed"] = True
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch_installed"] = False
        info["cuda_available"] = False
    return info


def _pandas_pipeline_test():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    df["z"] = df["x"] * df["y"]
    return {"rows": df.shape[0], "cols": df.shape[1], "z_sum": int(df["z"].sum())}


def _network_probe_sync(url, timeout=15):
    try:
        r = requests.head(url, timeout=timeout)
        return {"ok": True, "status_code": r.status_code}
    except Exception as e:
        return {"ok": False, "error": str(e)}


async def check_network():
    coros = [run_in_thread(_network_probe_sync, url, timeout=20)
             for url in DIAG_NETWORK_TARGETS.values()]
    results = await asyncio.gather(*[asyncio.create_task(c) for c in coros],
                                   return_exceptions=True)
    return {name: (res if not isinstance(res, Exception) else {"ok": False, "error": str(res)})
            for (name, _), res in zip(DIAG_NETWORK_TARGETS.items(), results)}


def _env_check(required=None):
    return {key: {"present": bool(os.getenv(key))} for key in (required or [])}


def _write_test(directory):
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
        name = f.name
        f.write("ok")
    try:
        return {"directory": directory, "write_ok": os.path.exists(name)}
    finally:
        os.unlink(name)


def _temp_write_test():
    return _write_test(tempfile.gettempdir())


def _app_write_test():
    return _write_test(os.getcwd())


def _installed_packages_sample():
    return {"sample_packages": sorted(f"{d.metadata['Name']}=={d.version}"
                                      for d in importlib.metadata.distributions())[:20]}


async def check_llm_keys_models():
    # Configuration-only check: no paid LLM calls from diagnostics.
    return {"provider": "AIPipe", "model": AIPIPE_MODEL,
            "key_present": bool(AIPIPE_API_KEY), "live_test": False}


async def check_duckdb():
    try:
        import duckdb
        with duckdb.connect(":memory:") as conn:
            conn.execute("SELECT 1")
        return {"duckdb": True}
    except Exception as e:
        return {"duckdb_error": str(e)}


async def check_playwright():
    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
            try:
                page = await browser.new_page()
                await page.goto("about:blank")
                return {"playwright_ok": True, "ua": (await page.evaluate("() => navigator.userAgent"))[:200]}
            finally:
                await browser.close()
    except Exception as e:
        return {"playwright_error": str(e)}


from fastapi import Query

@app.get("/summary")
async def diagnose(full: bool = Query(False)):
    started = datetime.utcnow()
    report: Dict = {"status": "ok", "server_time": _now_iso(), "checks": {}}

    tasks = {
        "env": run_in_thread(_env_check, ["AIPIPE_API_KEY", "AIPIPE_MODEL", "AIPIPE_BASE_URL", "LLM_TIMEOUT_SECONDS"], timeout=3),
        "system": run_in_thread(_system_info, timeout=15),
        "tmp_write": run_in_thread(_temp_write_test, timeout=10),
        "cwd_write": run_in_thread(_app_write_test, timeout=10),
        "packages": run_in_thread(_installed_packages_sample, timeout=20),
        "llm_keys_models": asyncio.create_task(check_llm_keys_models()),
        "pandas": run_in_thread(_pandas_pipeline_test, timeout=15),
        "network": asyncio.create_task(check_network()),
    }

    if full:
        tasks["duckdb"] = asyncio.create_task(check_duckdb())
        tasks["playwright"] = asyncio.create_task(check_playwright())
    results = {}
    for name, coro in tasks.items():
        try:
            results[name] = {"status": "ok", "result": await coro}
        except TimeoutError:
            results[name] = {"status": "timeout"}
        except Exception as e:
            results[name] = {"status": "error", "error": str(e)}

    report["checks"] = results
    failed = [k for k, v in results.items() if v.get("status") != "ok"]
    report["status"] = "warning" if failed else "ok"
    report["summary"] = {"failed_checks": failed}
    report["elapsed_seconds"] = (datetime.utcnow() - started).total_seconds()
    return report


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
