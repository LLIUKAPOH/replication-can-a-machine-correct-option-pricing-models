-- Run in DuckDB from the project root. Requires both private Parquet files.
-- Keep quote and day data separate on disk. This join is evaluated on demand.
create or replace temp view spx_research as
select o.*, o.mid > 0.125 as strict_sample, d.* exclude(date, spx_close, r, rate_carried)
from read_parquet('panel_spx/options.parquet') o
join read_parquet('panel_spx/daily_extended.parquet') d using(date);

select count(*) as inclusive_n,
       countif(strict_sample) as strict_n,
       count(distinct date) as sessions,
       count(distinct (date,optionid)) as distinct_keys
from spx_research;
