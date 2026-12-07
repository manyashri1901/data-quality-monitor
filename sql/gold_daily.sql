-- Gold layer: one row per daily file with volume, quality and sales metrics.
-- Inputs: received (one row per file), silver (valid rows), quarantine (rejected rows).
WITH sales AS (
    SELECT file_date,
           SUM(Quantity * Price)   AS revenue,
           COUNT(DISTINCT Invoice) AS orders,
           SUM(Quantity)           AS total_quantity
    FROM silver
    WHERE NOT is_cancellation
    GROUP BY file_date
),
cancels AS (
    SELECT file_date, COUNT(*) AS cancellation_rows
    FROM silver WHERE is_cancellation GROUP BY file_date
),
rejected AS (
    SELECT file_date, COUNT(*) AS rows_quarantined
    FROM quarantine GROUP BY file_date
)
SELECT r.file_date                                        AS date,
       r.rows                                             AS rows_received,
       COALESCE(q.rows_quarantined, 0)                    AS rows_quarantined,
       r.rows - COALESCE(q.rows_quarantined, 0)           AS rows_valid,
       COALESCE(q.rows_quarantined, 0) * 1.0 / r.rows     AS reject_share,
       ROUND(COALESCE(s.revenue, 0), 2)                   AS revenue,
       COALESCE(s.orders, 0)                              AS orders,
       ROUND(s.revenue / NULLIF(s.orders, 0), 2)          AS avg_order_value,
       COALESCE(s.total_quantity, 0)                      AS total_quantity,
       COALESCE(c.cancellation_rows, 0)                   AS cancellation_rows
FROM received r
LEFT JOIN sales s    ON s.file_date = r.file_date
LEFT JOIN cancels c  ON c.file_date = r.file_date
LEFT JOIN rejected q ON q.file_date = r.file_date
ORDER BY date;
