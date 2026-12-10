"""Safe deterministic AST arithmetic and financial formula calculator (no eval/exec)."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Callable, Optional, Tuple

from app.schemas import SourceCitation

_MAX_EXPRESSION_LEN = 256
_MAX_CALC_QUERY_LEN = 200
_MAX_POW_EXPONENT = 1000.0
_MAX_POW_BASE = 1e6

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": lambda x: float(abs(x)),
    "round": lambda x, n=0: float(round(x, int(n))),
    "min": lambda *args: float(min(args)),
    "max": lambda *args: float(max(args)),
}


class SafeMathError(ValueError):
    """Raised when an expression contains disallowed syntax, functions, or invalid values."""


def _preprocess_numeric_shorthand(expr: str) -> str:
    cleaned = expr.strip()
    cleaned = cleaned.replace("$", "")
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1 * 0.01)", cleaned)
    return cleaned


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise SafeMathError("Only numeric constants are allowed.")
        val = float(node.value)
        if not math.isfinite(val):
            raise SafeMathError("Non-finite constants are not allowed.")
        return val

    if isinstance(node, ast.UnaryOp):
        unary_fn = _UNARY_OPS.get(type(node.op))
        if unary_fn is None:
            raise SafeMathError(f"Unsupported unary operator: {type(node.op).__name__}")
        return float(unary_fn(_eval_ast_node(node.operand)))

    if isinstance(node, ast.BinOp):
        bin_fn = _BIN_OPS.get(type(node.op))
        if bin_fn is None:
            raise SafeMathError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise SafeMathError("Division by zero.")
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_POW_EXPONENT or abs(left) > _MAX_POW_BASE:
                raise SafeMathError("Exponentiation bounds exceeded.")
        result = float(bin_fn(left, right))
        if not math.isfinite(result):
            raise SafeMathError("Result is not finite.")
        return result

    if isinstance(node, ast.Call):
        if node.keywords:
            raise SafeMathError("Keyword arguments are not supported.")
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS:
            raise SafeMathError("Function call is not permitted.")
        if not node.args or len(node.args) > 8:
            raise SafeMathError("Invalid argument count.")
        evaluated_args = [_eval_ast_node(arg) for arg in node.args]
        result = float(_SAFE_FUNCTIONS[node.func.id](*evaluated_args))
        if not math.isfinite(result):
            raise SafeMathError("Function returned non-finite value.")
        return result

    raise SafeMathError(f"Disallowed syntax element: {type(node).__name__}")


def safe_eval_arithmetic(expression: str) -> float:
    """Safely evaluate a pure arithmetic expression via Python's AST without eval/exec."""
    if not expression or len(expression) > _MAX_EXPRESSION_LEN:
        raise SafeMathError("Expression empty or exceeds maximum length.")
    normalized = _preprocess_numeric_shorthand(expression)
    try:
        parsed = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise SafeMathError(f"Invalid arithmetic syntax: {exc.msg}") from exc
    return _eval_ast_node(parsed)


def pct_change(old_val: float, new_val: float) -> float:
    """Return percentage change ((new - old) / old) * 100."""
    if old_val == 0:
        raise SafeMathError("Cannot compute percentage change from zero baseline.")
    return ((new_val - old_val) / old_val) * 100.0


def cagr(start_val: float, end_val: float, periods: float) -> float:
    """Return Compound Annual Growth Rate in percent."""
    if start_val <= 0 or end_val < 0 or periods <= 0:
        raise SafeMathError("CAGR requires positive start value and periods.")
    return ((end_val / start_val) ** (1.0 / periods) - 1.0) * 100.0


def gross_margin(revenue: float, cogs: float) -> float:
    """Return gross margin percentage ((revenue - cogs) / revenue) * 100."""
    if revenue <= 0:
        raise SafeMathError("Revenue must be positive for gross margin.")
    return ((revenue - cogs) / revenue) * 100.0


def _scale_token(num_str: str, suffix: str | None) -> float:
    val = float(num_str.replace(",", ""))
    if not suffix:
        return val
    s = suffix.lower()
    if s == "k":
        return val * 1_000.0
    if s in {"m", "million"}:
        return val * 1_000_000.0
    if s in {"b", "billion"}:
        return val * 1_000_000_000.0
    return val


_NUM_PAT = r"\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*(k|m|b|million|billion)?\b"
_PCT_OF_RE = re.compile(
    rf"(?:calculate|compute|what\s+is)\s+(\d+(?:\.\d+)?)\s*%\s+of\s+{_NUM_PAT}",
    re.I,
)
_PCT_CHANGE_RE = re.compile(
    rf"(?:percentage|percent|%)\s+(?:change|growth|increase|decrease)\s+from\s+{_NUM_PAT}\s+to\s+{_NUM_PAT}",
    re.I,
)
_CAGR_RE = re.compile(
    rf"\bcagr\b.*?\bfrom\s+{_NUM_PAT}\s+to\s+{_NUM_PAT}\s+(?:over|in)\s+(\d+(?:\.\d+)?)\s*(?:years?|periods?)?",
    re.I,
)
_GROSS_MARGIN_RE = re.compile(
    rf"\bgross\s+margin\b.*?\brevenue\s*(?:of|=|:)?\s*{_NUM_PAT}.*?\bcogs\s*(?:of|=|:)?\s*{_NUM_PAT}",
    re.I,
)
_ARITH_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:calculate|compute|evaluate|solve|what\s+is)\s+([0-9\(\)\+\-\*/%\.,\$\s]+?)\s*\??$",
    re.I,
)
_BARE_TERM_RE = r"(?:\(\s*)*[\+\-]?\$?\d[\d,]*(?:\.\d+)?%?(?:\s*\))*"
_BARE_EXPR_RE = re.compile(rf"^{_BARE_TERM_RE}(?:\s*(?:\*\*|//|[\+\-\*/%])\s*{_BARE_TERM_RE})+(?:\s*=)?$")


def _fmt(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def try_calculate_query(query: str) -> Optional[Tuple[str, SourceCitation]]:
    """
    Deterministically evaluate explicit arithmetic or financial formula queries.

    Returns None for enterprise document or analytics questions that lack explicit operands.
    """
    text = re.sub(r"\s+", " ", query).strip()
    if not text or len(text) > _MAX_CALC_QUERY_LEN:
        return None
    citation = SourceCitation(
        department="general",
        source_file="deterministic_ast_calculator",
        section="AST Arithmetic Engine",
        score=1.0,
    )

    m_pct_of = _PCT_OF_RE.search(text)
    if m_pct_of:
        pct = float(m_pct_of.group(1))
        base = _scale_token(m_pct_of.group(2), m_pct_of.group(3))
        val = safe_eval_arithmetic(f"({pct} * 0.01) * {base}")
        return f"{pct}% of {_fmt(base)} is **{_fmt(val)}**.", citation

    m_chg = _PCT_CHANGE_RE.search(text)
    if m_chg:
        v1 = _scale_token(m_chg.group(1), m_chg.group(2))
        v2 = _scale_token(m_chg.group(3), m_chg.group(4))
        try:
            res = pct_change(v1, v2)
            return f"Percentage change from {_fmt(v1)} to {_fmt(v2)} is **{res:.2f}%**.", citation
        except SafeMathError as exc:
            return f"Calculation error: {exc}", citation

    m_cagr = _CAGR_RE.search(text)
    if m_cagr:
        v1 = _scale_token(m_cagr.group(1), m_cagr.group(2))
        v2 = _scale_token(m_cagr.group(3), m_cagr.group(4))
        n = float(m_cagr.group(5))
        try:
            res = cagr(v1, v2, n)
            return f"CAGR from {_fmt(v1)} to {_fmt(v2)} over {_fmt(n)} periods is **{res:.2f}%**.", citation
        except SafeMathError as exc:
            return f"Calculation error: {exc}", citation

    m_gm = _GROSS_MARGIN_RE.search(text)
    if m_gm:
        rev = _scale_token(m_gm.group(1), m_gm.group(2))
        cogs_val = _scale_token(m_gm.group(3), m_gm.group(4))
        try:
            res = gross_margin(rev, cogs_val)
            return f"Gross margin (Revenue {_fmt(rev)}, COGS {_fmt(cogs_val)}) is **{res:.2f}%**.", citation
        except SafeMathError as exc:
            return f"Calculation error: {exc}", citation

    m_pref = _ARITH_PREFIX_RE.match(text)
    candidate_expr: Optional[str] = None
    if m_pref:
        raw = m_pref.group(1).strip()
        if any(op in raw for op in ("+", "-", "*", "/", "%")):
            candidate_expr = raw
    elif _BARE_EXPR_RE.match(text):
        candidate_expr = text.rstrip("= ").strip()

    if candidate_expr:
        try:
            val = safe_eval_arithmetic(candidate_expr)
            return f"`{candidate_expr}` = **{_fmt(val)}**", citation
        except SafeMathError:
            return None

    return None
