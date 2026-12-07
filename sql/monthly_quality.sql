-- Monthly summary of the gold table.
SELECT strftime(date_trunc('month', date), '%Y-%m')          AS month,
       COUNT(*)                                              AS files,
       SUM(rows_received)                                    AS rows_received,
       SUM(rows_quarantined)                                 AS rows_quarantined,
       ROUND(1 - SUM(rows_quarantined) * 1.0 / SUM(rows_received), 4) AS pass_rate,
       ROUND(SUM(revenue), 2)                                AS revenue
FROM gold
GROUP BY 1
ORDER BY 1;
