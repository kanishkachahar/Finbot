-- PostgreSQL Row-Level Security (RLS) demo for FinBot department KPIs.
-- Loaded automatically on first container boot via /docker-entrypoint-initdb.d/.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'finbot_reader') THEN
        CREATE ROLE finbot_reader NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS department_kpis (
    id SERIAL PRIMARY KEY,
    department TEXT NOT NULL,
    period TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value NUMERIC(14, 2) NOT NULL,
    unit TEXT NOT NULL,
    sensitivity TEXT NOT NULL DEFAULT 'internal'
);

TRUNCATE TABLE department_kpis RESTART IDENTITY;

INSERT INTO department_kpis (department, period, metric_name, metric_value, unit, sensitivity) VALUES
    ('general', '2024-Q4', 'employee_engagement_score', 84.50, 'percent', 'general'),
    ('general', '2024-Q4', 'active_office_locations', 4.00, 'count', 'general'),
    ('engineering', '2024-Q4', 'deployment_frequency_weekly', 42.00, 'deploys_per_week', 'engineering'),
    ('engineering', '2024-Q4', 'p99_api_latency_ms', 118.00, 'ms', 'engineering'),
    ('finance', '2024-Q4', 'quarterly_revenue_usd', 12450000.00, 'USD', 'confidential'),
    ('finance', '2024-Q4', 'operating_margin_pct', 21.40, 'percent', 'confidential'),
    ('hr', '2024-Q4', 'avg_base_salary_usd', 114200.00, 'USD', 'restricted'),
    ('hr', '2024-Q4', 'annual_attrition_rate_pct', 6.80, 'percent', 'restricted'),
    ('marketing', '2024-Q4', 'instantwire_campaign_roi_pct', 312.00, 'percent', 'marketing'),
    ('marketing', '2024-Q4', 'customer_acquisition_cost_usd', 415.00, 'USD', 'marketing');

GRANT USAGE ON SCHEMA public TO finbot_reader;
GRANT SELECT ON TABLE department_kpis TO finbot_reader;

-- Enforce row-level security even for non-superuser role & table owners
ALTER TABLE department_kpis ENABLE ROW LEVEL SECURITY;
ALTER TABLE department_kpis FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS finbot_department_rls ON department_kpis;
CREATE POLICY finbot_department_rls ON department_kpis
    FOR SELECT
    TO finbot_reader
    USING (
        department = ANY (
            string_to_array(
                COALESCE(current_setting('app.allowed_departments', true), ''),
                ','
            )
        )
    );
