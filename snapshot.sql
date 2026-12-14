-- One row per customer at the start of the decision day (store time).
WITH past AS (
    SELECT customer, is_sale, day, pence, products,
           CAST(julianday(:cutoff) - julianday(day) AS INTEGER) AS age
    FROM invoices
    WHERE day >= date(:cutoff, '-90 days') AND day < :cutoff
),
features AS (
    SELECT customer,
           MIN(CASE WHEN is_sale = 1 THEN age END) AS recency,
           MAX(CASE WHEN is_sale = 1 THEN age END) AS oldest_sale,
           SUM(is_sale) AS orders,
           COUNT(DISTINCT CASE WHEN is_sale = 1 THEN day END) AS active_days,
           SUM(CASE WHEN age <= 30 THEN is_sale ELSE 0 END) AS recent_orders,
           SUM(CASE WHEN age BETWEEN 31 AND 60 THEN is_sale ELSE 0 END) AS prior_orders,
           SUM(CASE WHEN is_sale = 1 THEN pence ELSE 0 END) / 100.0 AS gross,
           AVG(CASE WHEN is_sale = 1 THEN products END) AS basket_width,
           AVG(CASE WHEN is_sale = 1 THEN pence END) / 100.0 AS avg_order,
           SUM(1 - is_sale) AS credits,
           -SUM(CASE WHEN is_sale = 0 THEN pence ELSE 0 END) / 100.0 AS credit_value
    FROM past
    GROUP BY customer
    HAVING SUM(is_sale) > 0
),
outcomes AS (
    SELECT DISTINCT customer
    FROM invoices
    WHERE day >= :cutoff AND day < date(:cutoff, '+30 days') AND is_sale = 1
)
SELECT features.*, CASE WHEN outcomes.customer IS NULL THEN 0 ELSE 1 END AS returned
FROM features LEFT JOIN outcomes USING (customer)
ORDER BY features.customer;
