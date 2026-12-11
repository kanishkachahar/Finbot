"""Role-gated structured analytics tool over HR CSV and quarterly Finance/Marketing metrics."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import PROJECT_ROOT, get_settings
from app.rbac import get_allowed_departments
from app.schemas import SourceCitation

_DANGEROUS_PATTERN = re.compile(
    r"\b(drop|delete|truncate|insert|update|alter|exec|eval|__import__|system|subprocess)\b|[;`$]",
    re.I,
)


class AnalyticsAccessError(PermissionError):
    """Raised when a user's role is not permitted to query a table or column."""


class AnalyticsValidationError(ValueError):
    """Raised when a query spec fails column, operator, or injection validation."""


class AnalyticsNotFoundError(AnalyticsValidationError):
    """Raised when a permitted analytics query matches zero records."""


class FilterSpec(BaseModel):
    """Single validated dataframe filter predicate."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(..., min_length=1, max_length=64)
    op: Literal["==", "!=", ">", ">=", "<", "<=", "contains", "in"]
    value: Any

    @field_validator("column")
    @classmethod
    def check_column_safe(cls, v: str) -> str:
        if _DANGEROUS_PATTERN.search(v) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v):
            raise ValueError(f"Invalid column identifier: {v}")
        return v

    @field_validator("value")
    @classmethod
    def check_value_safe(cls, v: Any) -> Any:
        if isinstance(v, str) and _DANGEROUS_PATTERN.search(v):
            raise ValueError("Potentially unsafe string in filter value")
        return v


class AnalyticsQuerySpec(BaseModel):
    """Whitelisted structured query specification executed with pandas."""

    model_config = ConfigDict(extra="forbid")

    table: str = Field(..., min_length=1, max_length=64)
    filters: List[FilterSpec] = Field(default_factory=list)
    group_by: Optional[str] = Field(default=None, max_length=64)
    metric: Literal["count", "sum", "mean", "min", "max"]
    target_column: Optional[str] = Field(default=None, max_length=64)

    @field_validator("table", "group_by", "target_column")
    @classmethod
    def check_identifier(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if _DANGEROUS_PATTERN.search(v) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v):
            raise ValueError(f"Invalid identifier: {v}")
        return v


@dataclass(frozen=True)
class TableSchema:
    """Metadata and RBAC policy for an analytics table."""

    name: str
    department: str
    source_file: str
    section: str
    df: pd.DataFrame
    numeric_columns: frozenset[str]
    column_acls: Dict[str, frozenset[str]]


def _parse_money_to_musd(amount_str: str, unit: str) -> float:
    val = float(amount_str.replace(",", ""))
    if unit.lower().startswith("b"):
        return round(val * 1000.0, 2)
    return round(val, 2)


def _load_finance_quarterly(data_dir: Path) -> pd.DataFrame:
    """Parse Q1-Q4 2024 metrics from data/finance/quarterly_financial_report.md."""
    report_path = data_dir / "finance" / "quarterly_financial_report.md"
    if not report_path.exists():
        return pd.DataFrame()

    text = report_path.read_text(encoding="utf-8")
    sections = re.split(r"^##\s+(Q[1-4])\s+-", text, flags=re.M)
    rows: List[Dict[str, Any]] = []
    for i in range(1, len(sections), 2):
        quarter = sections[i].strip()
        body = sections[i + 1]

        def _extract_money(label: str) -> float:
            m = re.search(rf"\*\*{re.escape(label)}\*\*:\s*\$([0-9.,]+)\s*(billion|million)", body, re.I)
            return _parse_money_to_musd(m.group(1), m.group(2)) if m else 0.0

        def _extract_pct(label: str) -> float:
            m = re.search(rf"\*\*{re.escape(label)}\*\*:\s*([0-9.]+)%", body, re.I)
            return float(m.group(1)) if m else 0.0

        rows.append(
            {
                "quarter": quarter,
                "revenue_musd": _extract_money("Revenue"),
                "gross_margin_pct": _extract_pct("Gross Margin"),
                "operating_income_musd": _extract_money("Operating Income"),
                "net_income_musd": _extract_money("Net Income"),
                "marketing_spend_musd": _extract_money("Marketing Spend"),
                "vendor_costs_musd": _extract_money("Vendor Costs"),
                "cash_flow_operations_musd": _extract_money("Cash Flow from Operations"),
            }
        )
    return pd.DataFrame(rows)


def _load_marketing_quarterly(data_dir: Path) -> pd.DataFrame:
    """Parse Q1-Q4 2024 targets from data/marketing/*q*_2024.md."""
    mkt_dir = data_dir / "marketing"
    if not mkt_dir.exists():
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for q_num in (1, 2, 3, 4):
        matches = sorted(mkt_dir.glob(f"*q{q_num}_2024.md"))
        if not matches:
            continue
        body = matches[0].read_text(encoding="utf-8")

        def _num(pattern: str) -> float:
            m = re.search(pattern, body, re.I)
            return float(m.group(1).replace(",", "")) if m else 0.0

        rows.append(
            {
                "quarter": f"Q{q_num}",
                "customer_acquisition_target": int(_num(r"\*\*Customer Acquisition Target\*\*:\s*([0-9,]+)")),
                "revenue_target_musd": _num(r"\*\*Revenue Target\*\*:\s*\$([0-9.]+)\s*million"),
                "marketing_spend_musd": _num(r"\*\*Marketing Spend\*\*:\s*\$([0-9.]+)\s*million"),
                "roi_target": _num(r"\*\*ROI Target\*\*:\s*([0-9.]+)x"),
                "conversion_rate_pct": _num(r"\*\*Conversion Rate Target\*\*:\s*([0-9.]+)%"),
                "cpa_usd": _num(r"\*\*Cost Per Acquisition \(CPA\)\*\*:\s*\$([0-9.]+)"),
            }
        )
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def load_analytics_tables(data_dir_str: str | None = None) -> Dict[str, TableSchema]:
    """Load structured HR, Finance, and Marketing tables into memory."""
    settings = get_settings()
    data_dir = Path(data_dir_str) if data_dir_str else settings.resolve_path(settings.data_dir)
    if not data_dir.exists():
        data_dir = PROJECT_ROOT / "data"

    tables: Dict[str, TableSchema] = {}

    hr_csv = data_dir / "hr" / "hr_data.csv"
    if hr_csv.exists():
        hr_df = pd.read_csv(hr_csv)
        tables["hr_employees"] = TableSchema(
            name="hr_employees",
            department="hr",
            source_file="hr_data.csv",
            section="HR Structured Employee Dataset (100 rows)",
            df=hr_df,
            numeric_columns=frozenset({"salary", "leave_balance", "leaves_taken", "attendance_pct", "performance_rating"}),
            column_acls={"salary": frozenset({"hr", "c_level"})},
        )

    fin_df = _load_finance_quarterly(data_dir)
    if not fin_df.empty:
        tables["finance_quarterly"] = TableSchema(
            name="finance_quarterly",
            department="finance",
            source_file="quarterly_financial_report.md",
            section="2024 Quarterly Financial Metrics ($ Millions)",
            df=fin_df,
            numeric_columns=frozenset(
                {
                    "revenue_musd",
                    "gross_margin_pct",
                    "operating_income_musd",
                    "net_income_musd",
                    "marketing_spend_musd",
                    "vendor_costs_musd",
                    "cash_flow_operations_musd",
                }
            ),
            column_acls={},
        )

    mkt_df = _load_marketing_quarterly(data_dir)
    if not mkt_df.empty:
        tables["marketing_quarterly"] = TableSchema(
            name="marketing_quarterly",
            department="marketing",
            source_file="marketing_report_q1_2024.md..market_report_q4_2024.md",
            section="2024 Quarterly Marketing Targets",
            df=mkt_df,
            numeric_columns=frozenset(
                {
                    "customer_acquisition_target",
                    "revenue_target_musd",
                    "marketing_spend_musd",
                    "roi_target",
                    "conversion_rate_pct",
                    "cpa_usd",
                }
            ),
            column_acls={},
        )

    return tables


def _normalize_quarter_value(value: Any) -> Any:
    """Normalize quarter expressions like 'Q2 2024' or '2024-Q2' to stored 'Q1'..'Q4'."""
    if isinstance(value, list):
        return [_normalize_quarter_value(item) for item in value]
    if isinstance(value, str):
        m = re.search(r"\b(q[1-4])\b", value.strip(), re.I)
        if m:
            return m.group(1).upper()
    return value


_SUPERLATIVE_MAX_RE = re.compile(r"\b(most|largest|highest|biggest|greatest|maximum|max|top)\b", re.I)
_SUPERLATIVE_MIN_RE = re.compile(r"\b(least|lowest|smallest|fewest|minimum|min|bottom)\b", re.I)


def superlative_summary(query: Optional[str], pairs: List[Tuple[str, float]]) -> Optional[str]:
    """Return one computed sentence naming the extreme group, or None.

    Deterministic (not LLM-written): only applies when the query asks for a
    highest/lowest group. The full grouped table is still shown by the caller.
    """
    if not query or not pairs:
        return None
    wants_max = bool(_SUPERLATIVE_MAX_RE.search(query))
    wants_min = bool(_SUPERLATIVE_MIN_RE.search(query))
    if wants_max == wants_min:  # neither, or contradictory
        return None
    target = max(v for _, v in pairs) if wants_max else min(v for _, v in pairs)
    winners = [name for name, v in pairs if v == target]
    word = "Highest" if wants_max else "Lowest"
    names = ", ".join(f"**{w}**" for w in winners)
    each = " each" if len(winners) > 1 else ""
    return f"{word} value: {names} ({round(target, 2):g}{each})."


def validate_and_execute_spec(
    spec: AnalyticsQuerySpec, role: str, query: Optional[str] = None
) -> Tuple[str, SourceCitation]:
    """
    Validate spec against table/column whitelists and RBAC rules, then execute via pandas.
    """
    tables = load_analytics_tables()
    if spec.table not in tables:
        raise AnalyticsValidationError(f"Unknown analytics table: {spec.table}")

    schema = tables[spec.table]
    allowed_depts = set(get_allowed_departments(role))

    # 1. Table-level RBAC check BEFORE accessing data
    if schema.department not in allowed_depts:
        raise AnalyticsAccessError(f"Role '{role}' cannot access table '{spec.table}'")

    valid_cols = set(schema.df.columns)
    referenced_cols: List[str] = [f.column for f in spec.filters]
    if spec.group_by:
        referenced_cols.append(spec.group_by)
    if spec.target_column:
        referenced_cols.append(spec.target_column)

    # 2. Column whitelist + Column-level ACL check
    for col in referenced_cols:
        if col not in valid_cols:
            raise AnalyticsValidationError(f"Unknown column '{col}' for table '{spec.table}'")
        restricted_roles = schema.column_acls.get(col)
        if restricted_roles is not None and role not in restricted_roles:
            raise AnalyticsAccessError(f"Role '{role}' cannot access column '{col}'")

    if spec.metric != "count":
        if not spec.target_column:
            raise AnalyticsValidationError(f"Metric '{spec.metric}' requires target_column")
        if spec.target_column not in schema.numeric_columns:
            raise AnalyticsValidationError(
                f"Metric '{spec.metric}' requires a numeric column, got '{spec.target_column}'"
            )

    # 3. Safe pandas filtering (no eval/exec)
    df = schema.df.copy()
    for f in spec.filters:
        series = df[f.column]
        filter_val = _normalize_quarter_value(f.value) if f.column == "quarter" else f.value
        if f.op == "==":
            if pd.api.types.is_string_dtype(series):
                df = df[series.astype(str).str.lower() == str(filter_val).lower()]
            else:
                df = df[series == filter_val]
        elif f.op == "!=":
            if pd.api.types.is_string_dtype(series):
                df = df[series.astype(str).str.lower() != str(filter_val).lower()]
            else:
                df = df[series != filter_val]
        elif f.op == ">":
            df = df[series > filter_val]
        elif f.op == ">=":
            df = df[series >= filter_val]
        elif f.op == "<":
            df = df[series < filter_val]
        elif f.op == "<=":
            df = df[series <= filter_val]
        elif f.op == "contains":
            df = df[series.astype(str).str.contains(str(filter_val), case=False, na=False, regex=False)]
        elif f.op == "in":
            vals = filter_val if isinstance(filter_val, list) else [filter_val]
            lowered = {str(v).lower() for v in vals}
            df = df[series.astype(str).str.lower().isin(lowered)]

    if df.empty:
        raise AnalyticsNotFoundError(
            f"No matching records found in '{schema.source_file}' for the requested filters."
        )

    # 4. Safe aggregation
    if spec.group_by:
        if spec.metric == "count":
            grouped = df.groupby(spec.group_by, dropna=False).size()
        else:
            assert spec.target_column is not None
            grouped = getattr(df.groupby(spec.group_by, dropna=False)[spec.target_column], spec.metric)()
        lines = [f"- **{idx}**: {round(float(val), 2):g}" for idx, val in grouped.items()]
        metric_desc = "count" if spec.metric == "count" else f"{spec.metric}({spec.target_column})"
        answer = (
            f"Analytics result from `{schema.source_file}` ({metric_desc} grouped by `{spec.group_by}`):\n\n"
            + "\n".join(lines)
        )
        summary = superlative_summary(query, [(str(i), float(v)) for i, v in grouped.items()])
        if summary:
            answer = summary + "\n\n" + answer
    else:
        if spec.metric == "count":
            val_num = int(len(df))
            answer = f"Analytics result from `{schema.source_file}`: **count = {val_num}** matching record(s)."
        else:
            assert spec.target_column is not None
            val_float = round(float(getattr(df[spec.target_column], spec.metric)()), 2)
            answer = (
                f"Analytics result from `{schema.source_file}`: "
                f"**{spec.metric}({spec.target_column}) = {val_float:,.2f}**"
            )

    citation = SourceCitation(
        department=schema.department,
        source_file=schema.source_file,
        section=schema.section,
        score=1.0,
    )
    return answer, citation


def parse_analytics_spec_deterministic(query: str, role: str) -> Optional[AnalyticsQuerySpec]:
    """
    Deterministic natural-language-to-spec parser for HR, Finance, and Marketing aggregations.
    Respects role when disambiguating shared concepts like 'marketing spend'.
    """
    q = query.lower()
    allowed_depts = set(get_allowed_departments(role))

    # Detect metric
    metric: Literal["count", "sum", "mean", "min", "max"] = "mean"
    if re.search(r"\b(how many|count|number of)\b", q):
        metric = "count"
    elif re.search(r"\b(total|sum|combined|overall)\b", q):
        metric = "sum"
    elif re.search(r"\b(minimum|lowest|min)\b", q):
        metric = "min"
    elif re.search(r"\b(maximum|highest|max)\b", q):
        metric = "max"
    elif re.search(r"\b(average|avg|mean)\b", q):
        metric = "mean"

    # Determine target table
    is_hr_query = any(w in q for w in ("employee", "employees", "staff", "salary", "salaries", "attendance", "leave", "performance rating", "location"))
    is_mkt_query = any(w in q for w in ("customer acquisition", "roi target", "cpa", "conversion rate", "marketing target", "marketing budget"))
    is_fin_query = any(w in q for w in ("revenue", "operating income", "net income", "gross margin", "vendor cost", "cash flow", "quarterly financial"))

    # Disambiguate "marketing spend": Finance has quarterly_financial_report ($500M-$650M); Marketing has $2M-$2.5M
    if "marketing spend" in q and not is_fin_query and not is_mkt_query:
        if "finance" in allowed_depts and "marketing" not in allowed_depts:
            is_fin_query = True
        elif "marketing" in allowed_depts and "finance" not in allowed_depts:
            is_mkt_query = True
        else:
            is_fin_query = True

    found_quarters = list(dict.fromkeys(q_tok.upper() for q_tok in re.findall(r"\b(q[1-4])\b", q)))
    if len(found_quarters) == 1:
        quarter_filters = [FilterSpec(column="quarter", op="==", value=found_quarters[0])]
    elif 1 < len(found_quarters) < 4:
        quarter_filters = [FilterSpec(column="quarter", op="in", value=found_quarters)]
    else:
        quarter_filters = []

    if is_hr_query:
        filters: List[FilterSpec] = []
        for dept_val in ("Sales", "Finance", "Business", "Marketing", "Quality Assurance", "Operations", "HR", "Technology", "Compliance", "Data", "Risk", "Product"):
            if re.search(rf"\bin\s+{re.escape(dept_val.lower())}\b", q):
                filters.append(FilterSpec(column="department", op="==", value=dept_val))
                break
        for loc_val in ("Pune", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Ahmedabad", "Chennai", "Kolkata", "Jaipur", "Lucknow"):
            if re.search(rf"\bin\s+{re.escape(loc_val.lower())}\b", q):
                filters.append(FilterSpec(column="location", op="==", value=loc_val))
                break

        group_by: Optional[str] = None
        if re.search(r"\b(by|per)\s+department\b", q):
            group_by = "department"
        elif re.search(r"\b(by|per)\s+location\b", q):
            group_by = "location"
        elif re.search(r"\b(by|per)\s+role\b", q):
            group_by = "role"

        target_col: Optional[str] = None
        if metric != "count":
            if "salary" in q or "salaries" in q or "compensation" in q or "pay" in q:
                target_col = "salary"
            elif "attendance" in q:
                target_col = "attendance_pct"
            elif "leave balance" in q:
                target_col = "leave_balance"
            elif "leaves taken" in q or "leave" in q:
                target_col = "leaves_taken"
            elif "performance" in q or "rating" in q:
                target_col = "performance_rating"

        if metric == "count" or target_col is not None:
            return AnalyticsQuerySpec(
                table="hr_employees",
                filters=filters,
                group_by=group_by,
                metric=metric,
                target_column=target_col,
            )

    if is_mkt_query:
        target_col = None
        if metric != "count":
            if "marketing spend" in q or "spend" in q:
                target_col = "marketing_spend_musd"
            elif "acquisition" in q or "customers" in q:
                target_col = "customer_acquisition_target"
            elif "revenue" in q:
                target_col = "revenue_target_musd"
            elif "roi" in q:
                target_col = "roi_target"
            elif "cpa" in q:
                target_col = "cpa_usd"
        if metric == "count" or target_col is not None:
            return AnalyticsQuerySpec(
                table="marketing_quarterly",
                filters=quarter_filters,
                group_by="quarter" if re.search(r"\b(by|per)\s+quarter\b", q) else None,
                metric=metric,
                target_column=target_col,
            )

    if is_fin_query:
        target_col = None
        if metric != "count":
            if "marketing spend" in q or "spend" in q:
                target_col = "marketing_spend_musd"
            elif "revenue" in q:
                target_col = "revenue_musd"
            elif "gross margin" in q:
                target_col = "gross_margin_pct"
            elif "operating income" in q:
                target_col = "operating_income_musd"
            elif "net income" in q:
                target_col = "net_income_musd"
            elif "vendor" in q:
                target_col = "vendor_costs_musd"
            elif "cash flow" in q:
                target_col = "cash_flow_operations_musd"
        if metric == "count" or target_col is not None:
            return AnalyticsQuerySpec(
                table="finance_quarterly",
                filters=quarter_filters,
                group_by="quarter" if re.search(r"\b(by|per)\s+quarter\b", q) else None,
                metric=metric,
                target_column=target_col,
            )

    return None


def parse_analytics_spec_with_llm(
    query: str,
    role: str,
    llm_json_caller: Any,
) -> Optional[AnalyticsQuerySpec]:
    """
    Ask a configured LLM to emit a JSON AnalyticsQuerySpec, then strictly validate with Pydantic.
    Falls back to deterministic parser if LLM output is invalid or unavailable.
    """
    tables = load_analytics_tables()
    schema_lines = []
    for tname, tschema in tables.items():
        cols = [c for c in tschema.df.columns]
        schema_lines.append(f"- {tname} (department={tschema.department}): columns={cols}")

    prompt = (
        "Convert the user's numeric/aggregation question into a JSON object matching ONLY these keys:\n"
        '{"table": str, "filters": [{"column": str, "op": "==|!=|>|>=|<|<=|contains|in", "value": any}], '
        '"group_by": str|null, "metric": "count|sum|mean|min|max", "target_column": str|null}\n'
        "Available tables (quarter values are stored as 'Q1', 'Q2', 'Q3', 'Q4'):\n"
        + "\n".join(schema_lines)
        + f"\nUser Question: {query}\nReturn ONLY valid JSON."
    )
    try:
        raw = llm_json_caller(prompt)
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            data = json.loads(match.group(0))
            return AnalyticsQuerySpec.model_validate(data)
    except Exception:
        pass
    return parse_analytics_spec_deterministic(query, role)
