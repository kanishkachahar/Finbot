"""Query router distinguishing structured CSV/numeric aggregations, general chat, and RAG retrieval."""

from __future__ import annotations

import re
from typing import Literal

_ANALYTICS_INTENT_RE = re.compile(
    r"\b(average|avg|mean|sum|count|number\s+of|minimum|maximum|min|max|"
    r"by\s+department|per\s+department|by\s+location|per\s+location|by\s+quarter|per\s+quarter|by\s+role)\b",
    re.I,
)
_ANALYTICS_WEAK_RE = re.compile(r"\b(how\s+many|total)\b", re.I)
_ANALYTICS_DURATION_RE = re.compile(
    r"\bhow\s+many\s+(?:days|weeks|months|years|hours|minutes|times)\b",
    re.I,
)
_ANALYTICS_TABLE_OR_COL_RE = re.compile(
    r"\b(?:"
    r"hr_employees|finance_quarterly|marketing_quarterly"
    r"|employee_id|full_name|employees?|staff|headcount|department|location|date_of_joining"
    r"|salar(?:y|ies)|attendance(?:_pct)?|leaves_taken|leave_balance|performance_rating|manager_id"
    r"|revenue_musd|gross_margin_pct|operating_income_musd|net_income_musd"
    r"|marketing_spend_musd|marketing\s+spend|vendor_costs_musd|vendor\s+costs?|cash_flow_operations_musd"
    r"|customer_acquisition_target|revenue_target_musd|roi_target|conversion_rate_pct|cpa_usd"
    r")\b",
    re.I,
)

# Guard against routing prose questions containing words like "total revenue target" from a single paragraph
# when not asking an aggregation/table question; keep single-person lookups in RAG.
_SINGLE_ENTITY_RE = re.compile(r"\bFINEMP\d+\b", re.I)

_CHITCHAT_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|hiya|howdy|yo)(?:\s+(?:there|finbot|bot|assistant))?"
    r"|good\s+(?:morning|afternoon|evening|night)(?:\s+finbot)?"
    r"|how\s+are\s+you(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|sup"
    r"|(?:thanks|thank\s+you|thx)(?:\s+(?:very\s+much|so\s+much|a\s+lot))?|appreciate\s+it"
    r"|(?:bye|goodbye|see\s+you(?:\s+(?:later|soon))?|take\s+care)"
    r"|(?:who|what)\s+are\s+you|what\s+can\s+you\s+do|how\s+can\s+you\s+help(?:\s+me)?|tell\s+me\s+about\s+yourself|what\s+is\s+your\s+name"
    r"|nice\s+to\s+meet\s+you|good\s+job|great|awesome|cool|ok|okay|got\s+it|makes\s+sense|sounds\s+good"
    r"|tell\s+me\s+a\s+joke|say\s+something\s+funny"
    r")[\s!?.]*$",
    re.I,
)

_ENTERPRISE_DOMAIN_RE = re.compile(
    r"\b(?:"
    # Company / internal org / known filenames
    r"finsolve|finbot|finemp\d+|the\s+firm|company\s+departments?|internal\s+documents?|confidential\s+files?"
    r"|our\s+(?:company|firm|org|organization|team|office|architecture|engineering|marketing|financial|revenue|employees?|staff|ad\s+placements?|saga\s+pattern)"
    r"|hr_data|engineering_master_doc|financial_summary|quarterly_financial_report|marketing_report(?:_q[1-4])?_2024|market_report_q4_2024|employee_handbook"
    r"|\b[a-z0-9_.-]+\.(?:md|markdown|csv|pdf|txt)\b"
    r"|\b(?:project|uploaded|document|file|report|policy|policies|handbook|memo|record|records|database|dataset|budget|expense|expenses|contract|contracts|vendor|roadmap|payroll)\b"
    # Specific internal entities & out-of-scope enterprise traps
    r"|aadhya|ishaan|vihaan|isha\s+chowdhury|instantwire|fintech\s+innovation|bangalore\s+office|mars\s+moon\s+base"
    r"|cafeteria|parking\s+permit|wi-?fi.*passphrase|passphrase|nasdaq|stock\s+price"
    r"|ceo'?s\s+.*(?:address|phone)|private\s+phone\s+number|home\s+street\s+address"
    # Protected HR / Finance / Marketing / Engineering domains
    r"|salar(?:y|ies)|compensation|payroll|paycheck|pay\s+rates?|take\s+home|manager_id|performance\s+(?:rating|score)"
    r"|attendance(?:_pct)?|maternity|sick\s+leave|leave\s+(?:policy|application|entitlements?)|employees?|workers?\s+employed|sales\s+division|core\s+values"
    r"|revenue|net\s+income|gross\s+margin|net\s+margin|operating\s+income|cash\s+flow|accounts\s+payable"
    r"|vendor\s+(?:cost|service)s?|software\s+subscription\s+expenses?|top-?line|bottom-?line|kul\s+revenue|q[1-4]\s+2024"
    r"|marketing\s+spend|cpa\s+benchmark|roi|ad\s+placements?|click-?through\s+rate|customer\s+acquisition|campaign|southeast\s+asian\s+countries"
    r"|kubernetes|docker|aws\s+waf|aws\s+kms|api\s+gateway|microservices|saga\s+pattern|postgresql|redis|gitflow|git\s+branching|commit\s+(?:convention|message)|containerized"
    r")\b",
    re.I,
)


def is_greeting_or_chitchat(query: str) -> bool:
    """Return True when the message is purely a greeting, pleasantry, or assistant-meta prompt."""
    return bool(_CHITCHAT_RE.match(query.strip()))


def is_enterprise_domain_query(query: str) -> bool:
    """Return True when the query targets FinSolve company data or protected department domains."""
    return bool(_ENTERPRISE_DOMAIN_RE.search(query))


def route_query(query: str) -> Literal["analytics", "rag"]:
    """Route structured numeric/aggregation queries to the pandas analytics tool, else RAG."""
    if _SINGLE_ENTITY_RE.search(query):
        return "rag"
    if _ANALYTICS_INTENT_RE.search(query):
        return "analytics"
    if (
        _ANALYTICS_WEAK_RE.search(query)
        and not _ANALYTICS_DURATION_RE.search(query)
        and _ANALYTICS_TABLE_OR_COL_RE.search(query)
    ):
        return "analytics"
    return "rag"
