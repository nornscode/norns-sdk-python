"""Code mode: run the programs a model writes, in the Monty sandbox.

A subagent in code mode (`Agent(load_tools="code")` or `Agent(code=True)`)
is offered a `run_code` tool. The model writes a short Python program that
calls its tools as functions. Norns sends the program to a worker serving
`run_code`, which runs it here, in Monty: Pydantic's sandboxed subset of
Python, with no files, network or environment.

    from norns import ToolWorker, code_tool

    ToolWorker(url, api_key=key).run([code_tool()], worker_id="code", serve_agents="shared")

The tools the program calls do not run here. Each call pauses the program:
this worker answers Norns with the call, Norns runs it on whichever worker
serves that tool (with the same policy, idempotency and credentials as a
call from the model), then sends the program back with the journal of every
call so far. This worker runs the program again from the top, answers each
call from the journal, and stops at the first call past it, or finishes.
That keeps nothing here between tasks: any code worker can continue any
program, and a program survives a worker restart.

Needs the `code` extra: `pip install norns-sdk[code]`.
"""

from __future__ import annotations

import atexit
import json
import logging
import threading
from dataclasses import dataclass
from typing import Any

from norns.agent import ToolDef

logger = logging.getLogger("norns.code")

NAME = "run_code"
PACK = "code"

# Defaults when core sends no limits.
DEFAULT_LIMITS = {
    "max_calls": 20,
    "max_memory": 4 * 1024 * 1024,
    "max_duration_secs": 5,
    "max_result_chars": 16_384,
}

# What the model reads back, at most.
MAX_OUTPUT_CHARS = 20_000
# Each call in the log shown to the model, at most.
LOG_PREVIEW_CHARS = 300


@dataclass
class Paused:
    """A tool handler's answer meaning "not finished: run these calls and
    send me back". Only `run_code` answers this way.

    `calls` is a list of `{"seq", "name", "arguments"}`.
    """

    calls: list[dict]


class _Diverged(Exception):
    pass


class _OverLimit(Exception):
    pass


_pool = None
_pool_lock = threading.Lock()


def _monty():
    try:
        import pydantic_monty
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise RuntimeError("code mode needs the sandbox: pip install 'norns-sdk[code]'") from e
    return pydantic_monty


def _get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            # One pool of sandbox processes for the life of this worker.
            pool = _monty().Monty()
            pool.__enter__()
            atexit.register(pool.__exit__, None, None, None)
            _pool = pool
        return _pool


def code_tool() -> ToolDef:
    """The `run_code` tool, for a worker to serve.

    Its description here is a placeholder: Norns shows the model its own,
    listing the functions of the subagent that calls it.
    """
    return ToolDef(
        name=NAME,
        description="Run a Python program that calls your tools. (Norns replaces this description.)",
        input_schema={
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
        handler=run_program,
        pack=PACK,
    )


def run_program(
    code: str = "",
    functions: list[dict] | None = None,
    journal: list[dict] | None = None,
    limits: dict | None = None,
    **_ignored,
) -> str | Paused:
    """Run `code` to its end or to its first call that the journal does not answer.

    Returns the text for the model, or `Paused` with the call to make.
    Raises `RuntimeError` with the text for the model when the program fails.
    """
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    functions = functions or []
    journal_by_seq = {e["seq"]: e for e in (journal or []) if isinstance(e.get("seq"), int)}
    by_name = {f["name"]: f for f in functions if isinstance(f.get("name"), str)}

    m = _monty()
    printed = m.CollectString(max_bytes=64 * 1024)
    seq = 0
    made: list[dict] = []
    awaited: dict[int, dict] = {}

    try:
        with _get_pool().checkout(
            script_name="program.py",
            limits={
                "max_memory": int(limits["max_memory"]),
                "max_feed_duration_secs": float(limits["max_duration_secs"]),
                "max_suspensions": int(limits["max_calls"]) * 4 + 100,
            },
        ) as session:
            snapshot = session.feed_start(code, print_callback=printed)

            while not isinstance(snapshot, m.MontyComplete):
                if isinstance(snapshot, m.NameLookupSnapshot):
                    # A name the program never defined and does not call:
                    # left undefined, so the program gets a NameError.
                    snapshot = snapshot.resume()
                    continue

                if isinstance(snapshot, m.FutureSnapshot):
                    # An awaited call (`await f()`), answered as a future
                    # below: settle it from the journal.
                    snapshot = snapshot.resume({i: awaited.pop(i) for i in snapshot.pending_call_ids})
                    continue

                if getattr(snapshot, "is_os_function", False):
                    snapshot = snapshot.resume_not_handled()
                    continue

                name = snapshot.function_name

                if name == "describe":
                    snapshot = snapshot.resume({"return_value": _describe(functions, snapshot.args, snapshot.kwargs)})
                    continue

                spec = by_name.get(name)
                if spec is None:
                    snapshot = snapshot.resume(
                        {"exc_type": "NameError", "message": f"name '{name}' is not defined"}
                    )
                    continue

                try:
                    arguments = _arguments(spec, snapshot.args, snapshot.kwargs)
                except TypeError as e:
                    snapshot = snapshot.resume({"exc_type": "TypeError", "message": str(e)})
                    continue

                seq += 1
                if seq > int(limits["max_calls"]):
                    raise _OverLimit(
                        f"The program made more than {limits['max_calls']} tool calls. "
                        "Split the work into smaller programs."
                    )

                entry = journal_by_seq.get(seq)
                if entry is None:
                    # Each call is one round trip: answering in place keeps
                    # replay exact. Calls under asyncio.gather go one by one.
                    return Paused(calls=[{"seq": seq, "name": name, "arguments": arguments}])

                if entry.get("name") != name or _canon(entry.get("arguments")) != _canon(arguments):
                    raise _Diverged(
                        f"The program is not deterministic: call {seq} was {entry.get('name')}"
                        f"({_short(entry.get('arguments'))}) and is now {name}({_short(arguments)})."
                    )

                made.append(entry)

                if entry.get("is_error"):
                    answer = {"exc_type": "RuntimeError", "message": f"{name} failed: {_text(entry.get('result'))}"}
                else:
                    answer = {"return_value": _value(entry.get("result"), int(limits["max_result_chars"]))}

                if snapshot.allow_eager_await:
                    # `await f()`: the sandbox wants an awaitable, so the
                    # answer is a future, settled at the next FutureSnapshot.
                    awaited[snapshot.call_id] = answer
                    snapshot = snapshot.resume({"future": ...})
                else:
                    snapshot = snapshot.resume(answer)

            return _finish(snapshot.output, printed.output, made)

    except (_Diverged, _OverLimit) as e:
        raise RuntimeError(_failure(str(e), printed.output, made)) from None
    except m.MontyError as e:
        raise RuntimeError(_failure(_error_text(e), printed.output, made)) from None


def _arguments(spec: dict, args: tuple, kwargs: dict) -> dict:
    """The tool's arguments from a call's, positional mapped by the stub's order."""
    schema = spec.get("parameters") or {}
    props = schema.get("properties") or {}
    required = list(schema.get("required") or [])
    order = sorted(k for k in props if k in required) + sorted(k for k in props if k not in required)

    if len(args) > len(order):
        raise TypeError(f"{spec['name']}() takes keyword arguments: {', '.join(order) or 'none'}")

    out = dict(zip(order, args))
    for k, v in (kwargs or {}).items():
        if k in out:
            raise TypeError(f"{spec['name']}() got multiple values for argument '{k}'")
        out[k] = v

    missing = [k for k in required if k not in out]
    if missing:
        raise TypeError(f"{spec['name']}() missing required argument(s): {', '.join(missing)}")

    # None means "not given" in the stubs.
    out = {k: v for k, v in out.items() if v is not None}
    return json.loads(json.dumps(out, default=str))


def _describe(functions: list[dict], args: tuple, kwargs: dict) -> str:
    wanted = (list(args) + list((kwargs or {}).values()) or [""])[0]
    found = [f for f in functions if f.get("name") == wanted or f.get("pack") == wanted]
    if not found:
        return f"No function or pack named {wanted!r}."
    return "\n\n".join(
        f"{f['name']}({', '.join(_signature(f))})\n{(f.get('description') or '').strip()}" for f in found
    )


def _signature(f: dict) -> list[str]:
    schema = f.get("parameters") or {}
    props = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    return [k if k in required else f"{k}=None" for k in sorted(props, key=lambda k: (k not in required, k))]


def _value(result: Any, cap: int) -> Any:
    """A tool's result as the program sees it: JSON parsed, else text."""
    if not isinstance(result, str):
        return result
    if len(result) > cap:
        return result[:cap] + f"\n[truncated: {len(result) - cap} more characters]"
    stripped = result.strip()
    if stripped[:1] in ("{", "[", '"') or stripped in ("true", "false", "null") or _is_number(stripped):
        try:
            return json.loads(stripped)
        except ValueError:
            return result
    return result


def _is_number(s: str) -> bool:
    try:
        float(s)
        return s != ""
    except ValueError:
        return False


def _canon(value: Any) -> str:
    return json.dumps(value or {}, sort_keys=True, default=str)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _short(value: Any, n: int = 120) -> str:
    text = _text(value)
    return text if len(text) <= n else text[:n] + "…"


def _render(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, indent=2, default=str)
    except (TypeError, ValueError):
        return repr(value)


def _call_log(made: list[dict]) -> str:
    lines = []
    for e in made:
        args = ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in (e.get("arguments") or {}).items())
        status = "error" if e.get("is_error") else "ok"
        lines.append(f"{e['seq']}. {e['name']}({_short(args, 200)}) -> {status}: {_short(e.get('result'), LOG_PREVIEW_CHARS)}")
    return "\n".join(lines)


def _finish(output: Any, printed: str, made: list[dict]) -> str:
    parts = [_render(output)]
    if printed.strip():
        parts.append("Printed:\n" + printed.strip())
    if made:
        parts.append("Calls:\n" + _call_log(made))
    return _cap("\n\n".join(parts))


def _failure(message: str, printed: str, made: list[dict]) -> str:
    parts = [f"The program failed: {message}"]
    if printed.strip():
        parts.append("Printed:\n" + printed.strip())
    if made:
        parts.append("Calls it made, with their results:\n" + _call_log(made))
    return _cap("\n\n".join(parts))


def _cap(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n[truncated: {len(text) - MAX_OUTPUT_CHARS} more characters]"


def _error_text(e: Exception) -> str:
    display = getattr(e, "display", None)
    if callable(display):
        try:
            return display()
        except Exception:  # pragma: no cover - formatting fallback
            pass
    return str(e)
