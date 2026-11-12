"""Terminus-2 Output Plumbing & Subprocess-Isolated Interceptor (`interceptor_sandbox.py`).

Combines:
1. Upstream `Terminus2._limit_output_length(output, max_bytes=10000)` keeping
   the first 5,000 UTF-8 bytes and last 5,000 UTF-8 bytes when terminal output
   is large.
2. AST validation + isolated `python3 -I` subprocess execution for the editable
   `3_output_plumbing/interceptor.py` component (`intercept_observation`).
"""

from __future__ import annotations

import ast
import json
import subprocess

ALLOWED_INTERCEPTOR_MODULES = frozenset({
    "re",
    "json",
    "math",
    "collections",
    "itertools",
    "string",
})

FORBIDDEN_AST_CALLS = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
})

BASELINE_INTERCEPTOR_CODE = """def intercept_observation(terminal_output: str, turn_idx: int) -> str:
    # Baseline passthrough observation plumbing
    return terminal_output
"""

_SUBPROCESS_INTERCEPTOR_DRIVER = """import json, sys

SAFE_BUILTINS = {
    "len": len, "min": min, "max": max, "sum": sum, "sorted": sorted,
    "enumerate": enumerate, "range": range, "str": str, "int": int,
    "float": float, "bool": bool, "list": list, "dict": dict, "set": set,
    "tuple": tuple, "any": any, "all": all, "abs": abs, "round": round,
    "zip": zip, "reversed": reversed, "isinstance": isinstance,
}

payload = json.loads(sys.stdin.read())
code_str = payload["code"]
terminal_output = payload["terminal_output"]
turn_idx = int(payload["turn_idx"])

import re, math, collections, itertools, string
allowed_modules = {
    "re": re, "json": json, "math": math,
    "collections": collections, "itertools": itertools, "string": string,
}
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root in allowed_modules:
        return allowed_modules[root]
    raise ImportError(f"Module {name!r} is blocked in interceptor sandbox")

SAFE_BUILTINS["__import__"] = safe_import
namespace = {"__builtins__": SAFE_BUILTINS}
exec(compile(code_str, "<interceptor>", "exec"), namespace, namespace)
fn = namespace["intercept_observation"]
out = fn(terminal_output, turn_idx)
sys.stdout.write(json.dumps({"result": str(out)}))
"""


def limit_output_length(output: str, max_bytes: int = 10_000) -> str:
  """Upstream `Terminus2._limit_output_length`: keeps first & last `max_bytes // 2` bytes."""
  output_bytes = output.encode("utf-8")
  if len(output_bytes) <= max_bytes:
    return output

  portion_size = max_bytes // 2
  first_portion = output_bytes[:portion_size].decode("utf-8", errors="ignore")
  last_portion = output_bytes[-portion_size:].decode("utf-8", errors="ignore")
  omitted_bytes = (
      len(output_bytes)
      - len(first_portion.encode("utf-8"))
      - len(last_portion.encode("utf-8"))
  )
  return (
      f"{first_portion}\n[... output limited to {max_bytes} bytes; "
      f"{omitted_bytes} interior bytes omitted ...]\n{last_portion}"
  )


def validate_interceptor_ast(code_str: str) -> tuple[bool, str]:
  """Validates `3_output_plumbing/interceptor.py` via Python AST before rollout."""
  if len(code_str) > 8000:
    return False, "interceptor.py exceeds 8000 characters."
  try:
    tree = ast.parse(code_str)
  except SyntaxError as exc:
    return False, f"SyntaxError in interceptor.py: {exc}"

  has_func = False
  for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "intercept_observation":
      has_func = True
    elif isinstance(node, ast.Import):
      for alias in node.names:
        root_mod = alias.name.split(".")[0]
        if root_mod not in ALLOWED_INTERCEPTOR_MODULES:
          return False, f"Disallowed import {alias.name!r} in interceptor.py."
    elif isinstance(node, ast.ImportFrom):
      root_mod = (node.module or "").split(".")[0]
      if root_mod not in ALLOWED_INTERCEPTOR_MODULES:
        return False, f"Disallowed from-import {node.module!r} in interceptor.py."
    elif isinstance(node, ast.Call):
      if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_AST_CALLS:
        return False, f"Disallowed builtin call {node.func.id!r} in interceptor.py."
    elif isinstance(node, ast.Attribute):
      if node.attr.startswith("__"):
        return False, f"Disallowed dunder attribute {node.attr!r} in interceptor.py."

  if not has_func:
    return (
        False,
        "interceptor.py must define `def intercept_observation(terminal_output: str, turn_idx: int) -> str:`",
    )
  return True, "OK"


def run_isolated_interceptor(
    code_str: str,
    terminal_output: str,
    turn_idx: int,
    timeout_sec: float = 2.0,
) -> str:
  """Runs `intercept_observation` in an isolated `python3 -I` child process."""
  if code_str.strip() == BASELINE_INTERCEPTOR_CODE.strip():
    return terminal_output
  ok_ast, _ = validate_interceptor_ast(code_str)
  if not ok_ast:
    return terminal_output

  payload = json.dumps({
      "code": code_str,
      "terminal_output": terminal_output,
      "turn_idx": turn_idx,
  })
  try:
    proc = subprocess.run(
        ["python3", "-I", "-c", _SUBPROCESS_INTERCEPTOR_DRIVER],
        input=payload,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        env={"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    if proc.returncode != 0:
      return terminal_output
    parsed = json.loads(proc.stdout)
    return str(parsed.get("result", terminal_output))
  except Exception:
    return terminal_output
