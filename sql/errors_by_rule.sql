-- Quarantined rows per failed rule. One row can fail several rules, so the
-- counts can add up to more than the number of quarantined rows.
SELECT split_part(trim(rule), ':', 1) AS rule,
       COUNT(*)                       AS rows
FROM (SELECT unnest(string_split(reason, ';')) AS rule FROM quarantine)
GROUP BY 1
ORDER BY rows DESC;
