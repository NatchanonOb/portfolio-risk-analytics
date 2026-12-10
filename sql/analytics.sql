-- ============================================================================
-- 1. v_aligned_prices: Cross-market calendar alignment (THB & USD valuations)
-- ============================================================================
CREATE OR REPLACE VIEW v_aligned_prices AS
WITH date_spine AS (
    SELECT DISTINCT trade_date
    FROM raw_prices
    WHERE ticker <> 'THB=X'
),
fx_raw AS (
    SELECT trade_date, close_price AS usd_thb
    FROM raw_prices
    WHERE ticker = 'THB=X'
),
fx_aligned AS (
    SELECT
        d.trade_date,
        LAST_VALUE(f.usd_thb IGNORE NULLS) OVER (
            ORDER BY d.trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS usd_thb
    FROM date_spine d
    LEFT JOIN fx_raw f ON d.trade_date = f.trade_date
),
grid AS (
    SELECT
        d.trade_date,
        h.ticker,
        h.market,
        h.currency,
        h.shares,
        h.avg_cost
    FROM date_spine d
    CROSS JOIN portfolio_holdings h
),
joined AS (
    SELECT
        g.trade_date,
        g.ticker,
        g.market,
        g.currency,
        g.shares,
        g.avg_cost,
        p.close_price AS raw_close,
        p.adj_close AS raw_adj_close,
        COALESCE(p.dividends, 0.0) AS dividends,
        fx.usd_thb
    FROM grid g
    LEFT JOIN raw_prices p
        ON g.trade_date = p.trade_date AND g.ticker = p.ticker
    LEFT JOIN fx_aligned fx
        ON g.trade_date = fx.trade_date
),
filled AS (
    SELECT
        trade_date,
        ticker,
        market,
        currency,
        shares,
        avg_cost,
        LAST_VALUE(raw_close IGNORE NULLS) OVER (
            PARTITION BY ticker ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS close_price,
        LAST_VALUE(raw_adj_close IGNORE NULLS) OVER (
            PARTITION BY ticker ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS adj_close,
        dividends,
        usd_thb,
        CASE WHEN currency = 'USD' THEN usd_thb ELSE 1.0 END AS fx_rate_to_thb
    FROM joined
)
SELECT
    trade_date,
    ticker,
    market,
    currency,
    shares,
    avg_cost,
    close_price,
    adj_close,
    dividends,
    usd_thb,
    fx_rate_to_thb,
    shares * close_price AS value_native,
    shares * close_price * fx_rate_to_thb AS value_thb,
    shares * adj_close * fx_rate_to_thb AS total_return_value_thb,
    CASE
        WHEN currency = 'USD' THEN shares * close_price
        ELSE (shares * close_price) / NULLIF(usd_thb, 0)
    END AS value_usd,
    CASE
        WHEN currency = 'USD' THEN shares * adj_close
        ELSE (shares * adj_close) / NULLIF(usd_thb, 0)
    END AS total_return_value_usd
FROM filled
WHERE close_price IS NOT NULL
  AND fx_rate_to_thb IS NOT NULL
  AND usd_thb IS NOT NULL;


-- ============================================================================
-- 2. v_daily_portfolio_scoped: Multi-scope (ALL/TH/US) daily THB & USD metrics
-- ============================================================================
CREATE OR REPLACE VIEW v_daily_portfolio_scoped AS
WITH scope_map AS (
    SELECT 'ALL' AS scope, ticker FROM portfolio_holdings
    UNION ALL
    SELECT market AS scope, ticker FROM portfolio_holdings
),
scope_counts AS (
    SELECT scope, COUNT(DISTINCT ticker) AS expected_assets
    FROM scope_map
    GROUP BY scope
),
scoped_prices AS (
    SELECT
        sm.scope,
        p.trade_date,
        p.ticker,
        p.market,
        p.value_thb,
        p.total_return_value_thb,
        p.value_usd,
        p.total_return_value_usd,
        p.usd_thb
    FROM v_aligned_prices p
    INNER JOIN scope_map sm ON p.ticker = sm.ticker
),
full_coverage_dates AS (
    -- Keep only dates where every holding within each scope has a valid price
    SELECT sp.scope, sp.trade_date
    FROM scoped_prices sp
    INNER JOIN scope_counts sc ON sp.scope = sc.scope
    GROUP BY sp.scope, sp.trade_date, sc.expected_assets
    HAVING COUNT(DISTINCT sp.ticker) = sc.expected_assets
),
daily_agg AS (
    SELECT
        sp.scope,
        sp.trade_date,
        SUM(sp.value_thb) AS portfolio_value_thb,
        SUM(sp.total_return_value_thb) AS total_return_value_thb,
        SUM(sp.value_usd) AS portfolio_value_usd,
        SUM(sp.total_return_value_usd) AS total_return_value_usd,
        SUM(CASE WHEN sp.market = 'US' THEN sp.value_thb ELSE 0 END) AS us_value_thb,
        SUM(CASE WHEN sp.market = 'TH' THEN sp.value_thb ELSE 0 END) AS th_value_thb,
        MAX(sp.usd_thb) AS usd_thb
    FROM scoped_prices sp
    INNER JOIN full_coverage_dates f
        ON sp.scope = f.scope AND sp.trade_date = f.trade_date
    GROUP BY sp.scope, sp.trade_date
),
with_returns AS (
    SELECT
        *,
        (total_return_value_thb / NULLIF(LAG(total_return_value_thb) OVER (PARTITION BY scope ORDER BY trade_date), 0)) - 1.0 AS daily_return_thb,
        MAX(total_return_value_thb) OVER (
            PARTITION BY scope ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS running_peak_thb,
        FIRST_VALUE(total_return_value_thb) OVER (PARTITION BY scope ORDER BY trade_date) AS initial_tr_thb,
        (total_return_value_usd / NULLIF(LAG(total_return_value_usd) OVER (PARTITION BY scope ORDER BY trade_date), 0)) - 1.0 AS daily_return_usd,
        MAX(total_return_value_usd) OVER (
            PARTITION BY scope ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS running_peak_usd,
        FIRST_VALUE(total_return_value_usd) OVER (PARTITION BY scope ORDER BY trade_date) AS initial_tr_usd
    FROM daily_agg
)
SELECT
    scope,
    trade_date,
    ROUND(portfolio_value_thb, 2) AS portfolio_value_thb,
    ROUND(total_return_value_thb, 2) AS total_return_value_thb,
    ROUND(portfolio_value_usd, 2) AS portfolio_value_usd,
    ROUND(total_return_value_usd, 2) AS total_return_value_usd,
    ROUND(us_value_thb, 2) AS us_value_thb,
    ROUND(th_value_thb, 2) AS th_value_thb,
    ROUND(usd_thb, 4) AS usd_thb,
    daily_return_thb,
    (total_return_value_thb / NULLIF(initial_tr_thb, 0)) - 1.0 AS cum_return_thb,
    (total_return_value_thb / NULLIF(running_peak_thb, 0)) - 1.0 AS drawdown_thb,
    CASE
        WHEN COUNT(daily_return_thb) OVER (
            PARTITION BY scope ORDER BY trade_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) >= 20
        THEN STDDEV_SAMP(daily_return_thb) OVER (
            PARTITION BY scope ORDER BY trade_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) * SQRT(252)
        ELSE NULL
    END AS rolling_vol_30d_thb,
    daily_return_usd,
    (total_return_value_usd / NULLIF(initial_tr_usd, 0)) - 1.0 AS cum_return_usd,
    (total_return_value_usd / NULLIF(running_peak_usd, 0)) - 1.0 AS drawdown_usd,
    CASE
        WHEN COUNT(daily_return_usd) OVER (
            PARTITION BY scope ORDER BY trade_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) >= 20
        THEN STDDEV_SAMP(daily_return_usd) OVER (
            PARTITION BY scope ORDER BY trade_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) * SQRT(252)
        ELSE NULL
    END AS rolling_vol_30d_usd
FROM with_returns
ORDER BY scope, trade_date;


-- Backward-compatible combined daily portfolio view
CREATE OR REPLACE VIEW v_daily_portfolio AS
SELECT
    trade_date,
    portfolio_value_thb,
    total_return_value_thb,
    us_value_thb,
    th_value_thb,
    usd_thb,
    daily_return_thb AS daily_return,
    cum_return_thb AS cum_return,
    drawdown_thb AS drawdown,
    rolling_vol_30d_thb AS rolling_vol_30d_ann
FROM v_daily_portfolio_scoped
WHERE scope = 'ALL'
ORDER BY trade_date;


-- ============================================================================
-- 3. v_position_summary_scoped: Latest holdings & weights per scope (ALL/TH/US)
-- ============================================================================
CREATE OR REPLACE VIEW v_position_summary_scoped AS
WITH scope_map AS (
    SELECT 'ALL' AS scope, ticker FROM portfolio_holdings
    UNION ALL
    SELECT market AS scope, ticker FROM portfolio_holdings
),
latest_dates AS (
    SELECT scope, MAX(trade_date) AS max_dt
    FROM v_daily_portfolio_scoped
    GROUP BY scope
),
latest_pos AS (
    SELECT
        sm.scope,
        p.trade_date,
        p.ticker,
        COALESCE(m.company_name, p.ticker) AS company_name,
        COALESCE(m.sector, 'Other') AS sector,
        COALESCE(m.asset_type, 'Stock') AS asset_type,
        p.market,
        p.currency,
        p.shares,
        p.avg_cost,
        p.close_price AS latest_price,
        p.usd_thb,
        p.fx_rate_to_thb,
        p.shares * p.avg_cost AS cost_native,
        p.value_native,
        p.value_thb,
        p.value_usd,
        (p.close_price / NULLIF(p.avg_cost, 0)) - 1.0 AS unrealized_pnl_pct
    FROM v_aligned_prices p
    INNER JOIN scope_map sm ON p.ticker = sm.ticker
    INNER JOIN latest_dates l ON sm.scope = l.scope AND p.trade_date = l.max_dt
    LEFT JOIN dim_assets m ON p.ticker = m.ticker
)
SELECT
    *,
    value_thb / NULLIF(SUM(value_thb) OVER (PARTITION BY scope), 0) AS weight_pct,
    SUM(value_thb) OVER (PARTITION BY scope, sector) / NULLIF(SUM(value_thb) OVER (PARTITION BY scope), 0) AS sector_weight_pct,
    SUM(value_thb) OVER (PARTITION BY scope, market) / NULLIF(SUM(value_thb) OVER (PARTITION BY scope), 0) AS market_weight_pct
FROM latest_pos
ORDER BY scope, value_thb DESC;


-- Backward-compatible combined position summary view
CREATE OR REPLACE VIEW v_position_summary AS
SELECT
    trade_date,
    ticker,
    company_name,
    sector,
    asset_type,
    market,
    currency,
    shares,
    avg_cost,
    latest_price,
    usd_thb,
    fx_rate_to_thb,
    cost_native,
    value_native,
    value_thb,
    value_usd,
    unrealized_pnl_pct,
    weight_pct,
    sector_weight_pct,
    market_weight_pct
FROM v_position_summary_scoped
WHERE scope = 'ALL'
ORDER BY value_thb DESC;


-- ============================================================================
-- 4. v_fx_decomposition_1y: 1-year return attribution (Asset Return vs. FX Impact)
-- ============================================================================
CREATE OR REPLACE VIEW v_fx_decomposition_1y AS
WITH bounds AS (
    SELECT
        MAX(trade_date) AS end_dt,
        CAST(MAX(trade_date) - INTERVAL 365 DAY AS DATE) AS target_start_dt
    FROM v_daily_portfolio
),
start_prices AS (
    SELECT
        p.ticker,
        p.market,
        p.currency,
        p.adj_close AS start_adj_close,
        p.fx_rate_to_thb AS start_fx,
        ROW_NUMBER() OVER (PARTITION BY p.ticker ORDER BY p.trade_date ASC) AS rn
    FROM v_aligned_prices p
    CROSS JOIN bounds b
    WHERE p.trade_date >= b.target_start_dt
),
end_prices AS (
    SELECT
        p.ticker,
        p.adj_close AS end_adj_close,
        p.fx_rate_to_thb AS end_fx,
        p.value_thb
    FROM v_aligned_prices p
    CROSS JOIN bounds b
    WHERE p.trade_date = b.end_dt
)
SELECT
    s.ticker,
    s.market,
    s.currency,
    ROUND(e.value_thb, 2) AS current_value_thb,
    ROUND(((e.end_adj_close / NULLIF(s.start_adj_close, 0)) - 1.0) * 100, 2) AS asset_return_1y_pct,
    ROUND(((e.end_fx / NULLIF(s.start_fx, 0)) - 1.0) * 100, 2) AS fx_return_1y_pct,
    ROUND((((e.end_adj_close * e.end_fx) / NULLIF(s.start_adj_close * s.start_fx, 0)) - 1.0) * 100, 2) AS total_thb_return_1y_pct,
    ROUND((
        (((e.end_adj_close * e.end_fx) / NULLIF(s.start_adj_close * s.start_fx, 0)) - 1.0)
        - ((e.end_adj_close / NULLIF(s.start_adj_close, 0)) - 1.0)
    ) * 100, 2) AS fx_impact_pct
FROM start_prices s
INNER JOIN end_prices e ON s.ticker = e.ticker
WHERE s.rn = 1
ORDER BY s.market DESC, total_thb_return_1y_pct DESC;


-- ============================================================================
-- 5. v_dividend_trap_screener: Dividend sustainability & yield-trap screening
-- ============================================================================
CREATE OR REPLACE VIEW v_dividend_trap_screener AS
WITH bounds AS (
    SELECT
        MAX(trade_date) AS end_dt,
        CAST(MAX(trade_date) - INTERVAL 365 DAY AS DATE) AS dt_1y_ago,
        CAST(MAX(trade_date) - INTERVAL 730 DAY AS DATE) AS dt_2y_ago
    FROM v_daily_portfolio
),
div_agg AS (
    SELECT
        p.ticker,
        SUM(CASE WHEN p.trade_date > b.dt_1y_ago THEN p.dividends ELSE 0 END) AS div_ttm,
        SUM(CASE WHEN p.trade_date <= b.dt_1y_ago AND p.trade_date > b.dt_2y_ago THEN p.dividends ELSE 0 END) AS div_prev_12m,
        SUM(p.dividends) AS div_3y_total
    FROM raw_prices p
    CROSS JOIN bounds b
    WHERE p.ticker <> 'THB=X'
    GROUP BY p.ticker
),
price_1y AS (
    SELECT
        p.ticker,
        p.close_price AS price_1y_ago,
        p.adj_close AS adj_1y_ago,
        ROW_NUMBER() OVER (PARTITION BY p.ticker ORDER BY p.trade_date ASC) AS rn
    FROM v_aligned_prices p
    CROSS JOIN bounds b
    WHERE p.trade_date >= b.dt_1y_ago
),
base AS (
    SELECT
        s.ticker,
        s.market,
        s.sector,
        s.currency,
        s.shares,
        s.avg_cost,
        s.latest_price,
        s.fx_rate_to_thb,
        COALESCE(d.div_ttm, 0.0) AS div_ttm,
        COALESCE(d.div_prev_12m, 0.0) AS div_prev_12m,
        COALESCE(d.div_3y_total, 0.0) AS div_3y_total,
        (COALESCE(d.div_ttm, 0.0) / NULLIF(s.latest_price, 0)) * 100.0 AS ttm_yield_pct,
        (COALESCE(d.div_ttm, 0.0) / NULLIF(s.avg_cost, 0)) * 100.0 AS yield_on_cost_pct,
        CASE
            WHEN COALESCE(d.div_prev_12m, 0.0) > 0
            THEN ((COALESCE(d.div_ttm, 0.0) - d.div_prev_12m) / d.div_prev_12m) * 100.0
            ELSE NULL
        END AS div_yoy_growth_pct,
        ((s.latest_price / NULLIF(p1.price_1y_ago, 0)) - 1.0) * 100.0 AS price_return_1y_pct,
        s.shares * COALESCE(d.div_ttm, 0.0) * s.fx_rate_to_thb AS est_annual_div_thb
    FROM v_position_summary s
    LEFT JOIN div_agg d ON s.ticker = d.ticker
    LEFT JOIN price_1y p1 ON s.ticker = p1.ticker AND p1.rn = 1
)
SELECT
    ticker,
    market,
    sector,
    ROUND(ttm_yield_pct, 2) AS ttm_yield_pct,
    ROUND(yield_on_cost_pct, 2) AS yield_on_cost_pct,
    ROUND(div_yoy_growth_pct, 2) AS div_yoy_growth_pct,
    ROUND(price_return_1y_pct, 2) AS price_return_1y_pct,
    ROUND(est_annual_div_thb, 2) AS est_annual_div_thb,
    CASE
        WHEN ttm_yield_pct < 1.5 THEN 'Growth / Low Yield'
        WHEN ttm_yield_pct >= 4.0 AND price_return_1y_pct < -10.0 AND COALESCE(div_yoy_growth_pct, 0) < 0
            THEN 'High Risk: Dividend Trap'
        WHEN ttm_yield_pct >= 4.0 AND (price_return_1y_pct < -5.0 OR COALESCE(div_yoy_growth_pct, 0) < -5.0)
            THEN 'Watchlist: Yield / Cut Risk'
        WHEN ttm_yield_pct >= 3.0 AND price_return_1y_pct >= -5.0
            THEN 'Healthy Income'
        ELSE 'Moderate Dividend'
    END AS dividend_status
FROM base
ORDER BY ttm_yield_pct DESC;


-- ============================================================================
-- 6. v_dividend_audit: Seasonality-aware (H1/H2) special dividend anomaly audit
-- ============================================================================
CREATE OR REPLACE VIEW v_dividend_audit AS
WITH bounds AS (
    SELECT
        MAX(trade_date) AS end_dt,
        CAST(MAX(trade_date) - INTERVAL 365 DAY AS DATE) AS dt_1y_ago
    FROM v_daily_portfolio
),
div_events AS (
    SELECT
        p.ticker,
        p.trade_date,
        p.dividends,
        CASE
            WHEN EXTRACT(MONTH FROM p.trade_date) <= 6 THEN 'H1'
            ELSE 'H2'
        END AS payout_half
    FROM raw_prices p
    WHERE p.ticker <> 'THB=X'
      AND p.dividends > 0
),
seasonal_baseline AS (
    SELECT
        ticker,
        payout_half,
        COUNT(*) AS half_count_3y,
        MEDIAN(dividends) AS half_median_payout
    FROM div_events
    GROUP BY ticker, payout_half
),
ticker_baseline AS (
    SELECT
        ticker,
        COUNT(*) AS payout_count_3y,
        MEDIAN(dividends) AS overall_median_payout
    FROM div_events
    GROUP BY ticker
),
ttm_classified AS (
    SELECT
        e.ticker,
        e.trade_date,
        e.payout_half,
        e.dividends,
        CASE
            WHEN sb.half_count_3y >= 2 THEN sb.half_median_payout
            ELSE tb.overall_median_payout
        END AS ref_median,
        CASE
            WHEN (sb.half_count_3y >= 2 AND e.dividends > sb.half_median_payout * 1.50)
              OR (sb.half_count_3y < 2 AND tb.payout_count_3y >= 3 AND e.dividends > tb.overall_median_payout * 1.50)
            THEN 1
            ELSE 0
        END AS is_anomaly,
        CASE
            WHEN sb.half_count_3y >= 2 AND e.dividends > sb.half_median_payout * 1.50
                THEN sb.half_median_payout
            WHEN sb.half_count_3y < 2 AND tb.payout_count_3y >= 3 AND e.dividends > tb.overall_median_payout * 1.50
                THEN tb.overall_median_payout
            ELSE e.dividends
        END AS regular_component,
        CASE
            WHEN sb.half_count_3y >= 2 AND e.dividends > sb.half_median_payout * 1.50
                THEN e.dividends - sb.half_median_payout
            WHEN sb.half_count_3y < 2 AND tb.payout_count_3y >= 3 AND e.dividends > tb.overall_median_payout * 1.50
                THEN e.dividends - tb.overall_median_payout
            ELSE 0.0
        END AS special_component
    FROM div_events e
    CROSS JOIN bounds dt
    INNER JOIN seasonal_baseline sb
        ON e.ticker = sb.ticker AND e.payout_half = sb.payout_half
    INNER JOIN ticker_baseline tb
        ON e.ticker = tb.ticker
    WHERE e.trade_date > dt.dt_1y_ago
),
ttm_agg AS (
    SELECT
        ticker,
        COUNT(*) AS payout_count_ttm,
        SUM(dividends) AS ttm_div_total,
        SUM(regular_component) AS est_regular_div_ttm,
        SUM(special_component) AS est_special_div_ttm,
        SUM(is_anomaly) AS anomaly_events_ttm
    FROM ttm_classified
    GROUP BY ticker
)
SELECT
    s.ticker,
    s.market,
    s.sector,
    COALESCE(a.payout_count_ttm, 0) AS payout_count_ttm,
    ROUND(COALESCE(a.ttm_div_total, 0.0), 4) AS ttm_div_total,
    ROUND(COALESCE(a.est_regular_div_ttm, 0.0), 4) AS est_regular_div_ttm,
    ROUND(COALESCE(a.est_special_div_ttm, 0.0), 4) AS est_special_div_ttm,
    ROUND((COALESCE(a.ttm_div_total, 0.0) / NULLIF(s.latest_price, 0)) * 100.0, 2) AS ttm_yield_pct,
    ROUND((COALESCE(a.est_regular_div_ttm, 0.0) / NULLIF(s.latest_price, 0)) * 100.0, 2) AS regular_yield_pct,
    CASE
        WHEN COALESCE(a.ttm_div_total, 0.0) = 0 THEN 'No Dividends'
        WHEN COALESCE(a.anomaly_events_ttm, 0) > 0
             AND (a.est_special_div_ttm / NULLIF(a.ttm_div_total, 0)) >= 0.25
            THEN 'Special Dividend Spike'
        WHEN COALESCE(a.anomaly_events_ttm, 0) > 0
            THEN 'Elevated Payout (Review)'
        ELSE 'Regular / Consistent'
    END AS audit_status
FROM v_position_summary s
LEFT JOIN ttm_agg a ON s.ticker = a.ticker
ORDER BY ttm_yield_pct DESC;