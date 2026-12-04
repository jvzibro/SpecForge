# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Answer extraction and comparison helpers shared by scored tasks."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import uuid
from typing import Optional

REASON_STEP_BY_STEP = (
    "\nPlease reason step by step, and put your final answer within \\boxed{}."
)

_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", re.IGNORECASE)
_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_FUNCTION = re.compile(r"(def\s+\w+\s*\(.*?)(?=\n\S|\Z)", re.DOTALL)


def extract_boxed(text: str) -> Optional[str]:
    """Return the content of the last ``\\boxed{...}``, handling nested braces."""
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    index = start + len("\\boxed")
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text):
        return None
    if text[index] != "{":
        # ``\boxed 42`` without braces: take the next token.
        match = re.match(r"\S+", text[index:])
        return match.group(0) if match else None
    depth = 0
    for end in range(index, len(text)):
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
            if depth == 0:
                return text[index + 1 : end].strip()
    return None


def extract_last_number(text: str) -> Optional[str]:
    """Return the last number in ``text`` with thousands separators removed."""
    matches = _NUMBER.findall(text.replace(",", ""))
    return matches[-1] if matches else None


def extract_final_number(text: str) -> Optional[str]:
    """Boxed answer when present, otherwise the last number in the text."""
    boxed = extract_boxed(text)
    if boxed is not None:
        return extract_last_number(boxed) or boxed
    return extract_last_number(text)


def numbers_equal(prediction: Optional[str], label: Optional[str]) -> bool:
    """Compare two answers as numbers, falling back to normalized strings."""
    if prediction is None or label is None:
        return False
    pred = prediction.strip().replace(",", "").rstrip(".")
    ref = label.strip().replace(",", "").rstrip(".")
    if pred == ref:
        return True
    try:
        return abs(float(pred) - float(ref)) < 1e-6
    except ValueError:
        return False


def normalize_math(answer: str) -> str:
    """Canonicalize a LaTeX/plain math answer for string comparison."""
    text = answer.strip()
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\!", "").replace("\\,", "").replace("\\;", "")
    text = text.replace("$", "").replace(" ", "")
    text = re.sub(r"\\dfrac|\\tfrac", r"\\frac", text)
    text = text.rstrip(".")
    return text.lower()


def math_answers_equal(prediction: Optional[str], label: Optional[str]) -> bool:
    if prediction is None or label is None:
        return False
    if numbers_equal(prediction, label):
        return True
    return normalize_math(prediction) == normalize_math(label)


def extract_choice(text: str, choices: str = "ABCD") -> Optional[str]:
    """Return the selected multiple-choice letter.

    Explicit ``\\boxed{X}`` and ``Answer: X`` style markers win; otherwise the
    last standalone uppercase letter from ``choices`` is used.
    """
    letters = re.escape(choices)
    explicit = [
        rf"\\boxed\{{\s*(?:\\text\{{\s*)?([{letters}])(?:\s*\}})?\s*\}}",
        rf"(?:(?i:answer)|答案)\s*(?:\*\*|__|\*)?\s*"
        rf"(?:(?i:is)|为|是|[:：])"
        rf"(?:\s*(?:(?i:is)|为|是|[:：]|\*\*|__|\*|`|\(|\[))*\s*"
        rf"([{letters}])(?![A-Za-z])",
    ]
    for pattern in explicit:
        matches = re.findall(pattern, text)
        if matches:
            return matches[-1]
    matches = re.findall(rf"(?<![A-Za-z])([{letters}])(?![A-Za-z])", text)
    return matches[-1] if matches else None


def _dedent_block(code: str) -> Optional[str]:
    # str.strip() would unindent only the first line of an indented body
    cleaned = textwrap.dedent(code).strip("\r\n")
    return cleaned if cleaned.strip() else None


def extract_python_code(text: str) -> Optional[str]:
    """Return the first fenced Python block, else the first function, else all."""
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        return _dedent_block(blocks[0])
    match = _FUNCTION.search(text)
    if match:
        return match.group(1).strip()
    return _dedent_block(text)


def _cleanup_evaluation_process(process) -> None:
    """Reap the interpreter and kill its owned POSIX process group."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    process.wait()


def run_python_tests(program: str, timeout_seconds: float = 10.0) -> bool:
    """Run ``program`` in a fresh interpreter and verify it reaches the end marker.

    The program is model-generated code plus test assertions. Checking an
    end-of-script marker prevents model code that exits early with status 0
    (e.g. ``unittest.main()``) from skipping the test harness. The harness
    owns the interpreter's POSIX process group until scoring is complete.

    A subprocess isolates the benchmark from infinite loops and crashes, but
    it is not a security sandbox: only run scored code tasks in an isolated
    environment.
    """
    with tempfile.TemporaryDirectory(prefix="specforge-bench-") as workdir:
        path = os.path.join(workdir, "program.py")
        wrapper = os.path.join(workdir, "evaluate.py")
        # a file, not stdout: generated code may print without bound
        marker = os.path.join(workdir, f"passed-{uuid.uuid4().hex}")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{program}\n")
        with open(wrapper, "w", encoding="utf-8") as handle:
            handle.write(
                "import runpy as _specforge_runpy\n"
                "import sys as _specforge_sys\n"
                "from pathlib import Path as _specforge_Path\n"
                "_original_argv = _specforge_sys.argv[:]\n"
                "try:\n"
                f"    _specforge_sys.argv = [{path!r}]\n"
                "    try:\n"
                f"        _specforge_runpy.run_path({path!r}, "
                "run_name='__main__')\n"
                "    except SystemExit:\n"
                "        raise SystemExit(1)\n"
                "finally:\n"
                "    _specforge_sys.argv = _original_argv\n"
                f"_specforge_Path({marker!r}).touch()\n"
            )
        popen_kwargs = {"start_new_session": True} if os.name == "posix" else {}
        process = subprocess.Popen(
            [sys.executable, wrapper],
            cwd=workdir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            **popen_kwargs,
        )
        try:
            returncode = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            return False
        finally:
            _cleanup_evaluation_process(process)
        return returncode == 0 and os.path.exists(marker)


__all__ = [
    "REASON_STEP_BY_STEP",
    "extract_boxed",
    "extract_choice",
    "extract_final_number",
    "extract_last_number",
    "extract_python_code",
    "math_answers_equal",
    "normalize_math",
    "numbers_equal",
    "run_python_tests",
]
