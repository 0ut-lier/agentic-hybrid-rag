# RetailPulse Commerce Ltd. — FY2025 Supply Chain & Financial Filing

## Financial Highlights
RetailPulse Commerce Ltd. (Ticker: RPLS, Filing ID: RPLS-10K-2025) reported FY2025 consolidated revenue of $12,450 million compared to $11,200 million in FY2024. Net income totaled $1,120.5 million in FY2025 versus $952.0 million in FY2024. Inventory carrying cost fell from $640 million to $556 million after rolling out automated regional demand forecasting across 14 retail divisions.

## Demand Forecasting & Inventory Systems
The Replenishment Engine RP-FORECAST-V4 runs nightly on BigQuery and Apache Airflow, exporting LightGBM models via ONNX Runtime. Model governance policy GOV-ML-07 mandates automated Root Cause Analysis (RCA) whenever weekly forecast WAPE exceeds 11.5% in any division. Confidence-flagging alerts (Code ALERT-INV-308) suppress automatic purchase orders when store in-stock rates fall below 62%.

## Store Operations & Debt Profile
RetailPulse ended FY2025 with 1,840 active stores, $2,180 million in total debt, and $1,090 million in cash and short-term investments. Promotional markdown waste dropped 14.2% year-over-year following Prophet seasonal decomposition integration.
