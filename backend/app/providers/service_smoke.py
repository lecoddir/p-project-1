"""Optional persistent ceiling for the synthetic service acceptance check."""
import json
import sqlite3
from contextlib import closing, contextmanager

from .openai_client import ProviderError


# Integer nano-USD per token, with a 2x margin over the most expensive
# short-context Standard input category (12h write) and output rates.
MAX_POSTS = 24
CAP_NANO_USD = 1_000_000_000
INPUT_RATE = 500
OUTPUT_RATE = 1000
MAX_INPUT = 100_000
MAX_OUTPUT = 8192


@contextmanager
def single_request(path):
    if not path:
        yield
        return
    # Independent lock database so the reservation and usage remain durable.
    # The OS releases this lock even when the guarded provider process is killed.
    with closing(sqlite3.connect(str(path)+".lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ProviderError("smoke_request_in_progress") from exc
        yield


def reserve(path, purpose, body):
    if not path:
        return None
    upper_input = len(json.dumps(body,ensure_ascii=False).encode()) + 4096
    output = body.get("max_output_tokens", MAX_OUTPUT)
    if upper_input > MAX_INPUT or type(output) is not int or not 0 < output <= MAX_OUTPUT:
        raise ProviderError("smoke_input_limit")
    cost = upper_input * INPUT_RATE + output * OUTPUT_RATE
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS calls (purpose TEXT, usage TEXT)")
        conn.execute("""CREATE TABLE IF NOT EXISTS reservations
            (id INTEGER PRIMARY KEY,input_upper INTEGER,output_upper INTEGER,nano_usd INTEGER)""")
        count, reserved = conn.execute("""SELECT COUNT(*), COALESCE(SUM(COALESCE(r.nano_usd,?)),0)
            FROM calls c LEFT JOIN reservations r ON c.rowid=r.id""",
            (MAX_INPUT*INPUT_RATE+MAX_OUTPUT*OUTPUT_RATE,)).fetchone()
        if count >= MAX_POSTS:
            raise ProviderError("smoke_call_limit")
        if reserved + cost > CAP_NANO_USD:
            raise ProviderError("smoke_cost_limit")
        ident = conn.execute("INSERT INTO calls(purpose) VALUES (?)",(purpose,)).lastrowid
        conn.execute("INSERT INTO reservations VALUES(?,?,?,?)",(ident,upper_input,output,cost))
        return ident


def record(path, attempt, usage):
    if attempt is not None:
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("UPDATE calls SET usage=? WHERE rowid=?", (json.dumps(usage), attempt))
