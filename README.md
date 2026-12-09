# open loop in natura economic planning
An initial implementation of "open loop in natura economic planning". Note that
this is not your standard "data - train - validate - test" machine learning code, the
topic of the paper is very different, and the purpose of the experiments is to showcase
feasibility, rather then benchmark vs a previous method (which does not exist). 

All generated plot data is in `./output/results`. All data required for the
village experiment is in `./data/village/`. The random generated matrices are missing, but
(a) they can be generated using `./generate_matrices.py` (b) they are 22GB. 

To plot minimum-needs fulfillment, luxury request rates, Luxury Good allocation,
and cumulative want changes from `output/results/selviaria.csv`, run:

```bash
python plot_luxury_allocation.py
```

The output is written to `output/plots/luxury-allocation.png`. Use `--input` and `--output`
to select another CSV or PNG destination.

The rows in `data/village/profiles.csv` define minimum needs per citizen profile.
`data/village/luxury_profiles.csv` defines each profile's maximum luxury wants
per good; luxury requests use the separate `Luxury Good` product, which is produced
from the `Luxury Industry Good` industry product. These caps default to zero until configured. On each tick, profiles may
submit lower luxury wants but cannot alter their minimum needs. A submitted luxury
want is a target amount; the planner initially requests 0% of it per tick.
The request rate starts at 0% and increases by 0.000001 percentage points after
each fulfilled active cycle, up to 100%; an unfulfilled active request resets it
to 0%. A positive target is active even when its 0% installment is zero, and that
zero installment counts as fulfilled to start the ramp. With no active target, the
rate stays unchanged. `CitizenPopulation`
pairs the profiles with their citizen counts and evaluates utility from actual
receipts: minimum-needs fulfillment first, then diminishing-return luxury utility.
For strategy experiments, profiles can additionally provide private `minimum_needs`
and per-good `utility_values`; `individual_utility(profile, received)` sums the
profile's per-good values when all minimum needs are met, and otherwise returns
`unmet_needs_utility` (default `-1e9`). `demands_for_strategy(strategy)` calls a
strategy with each profile name and a copy of its minimum-needs vector, then validates
the returned actual demand vector. The default truthful strategy returns that needs
vector unchanged. This separates requested quantities from private values and needs
without changing the existing planner's demand behavior.
It also tracks cumulative fulfilled luxury quantities per profile and good in
`total_luxuries_fulfilled`; these totals reset between independent investment runs.
The simulation CSV records these running totals, and `plot_luxury_allocation.py`
plots them by profile.

For a 20-class strategy fixture, `data/village/strategy_profiles.csv` defines the
per-tick baseline needs, `strategy_utility_values.csv` gives each class's private
per-good utility weights, and `strategy_luxury_profiles.csv` sets luxury caps. Load
them with `CitizenPopulation.from_dataframe`, passing the latter two as
`utility_values_df` and `luxury_max_wants_df` and a count for every class; the
default unmet-needs utility is `-1e9`. The fixture is synthetic and uses equal
class counts as a straightforward starting point.

```python
import pandas as pd
from planning.population import CitizenPopulation

profiles = pd.read_csv("data/village/strategy_profiles.csv")
population = CitizenPopulation.from_dataframe(
    profiles,
    counts={name: 1 for name in profiles["Name"]},
    utility_values_df=pd.read_csv("data/village/strategy_utility_values.csv"),
    luxury_max_wants_df=pd.read_csv("data/village/strategy_luxury_profiles.csv"),
    unmet_needs_utility=-1e9,
)
```

Important: these private utility weights currently affect
`individual_utility`, not the allocation objective in `plan_tick`. Likewise,
`demands_for_strategy` returns validated strategy demands, but `plan_tick` still
plans from `demand_vectors`. To compare strategic reports through the planner,
the experiment must explicitly apply each strategy's returned demand vector (and
score allocations with `individual_utility`); otherwise strategy comparisons
won't change allocations or measure the private utility vectors.

The planner maximizes minimum-needs fulfillment subject to inventory and labor
bounds. When full minimum needs cannot be met, luxury requests are refused. Otherwise,
workers are considered in ascending order of the total quantity they request across
luxury goods; the planner accepts as many lower-request workers as resources allow and
refuses the remaining requests. Refused workers still receive minimum-needs
allocations and continue working at full population labor, so an unaffordable or
unfulfilled luxury target does not pause labour. Accepted workers' requests are not
scaled. Accepted and refused worker counts are returned with the adjusted requests.

Each investment run starts with zero luxury wants. Luxury requests are included in
the next tick's demand only when that profile's minimum-needs fulfillment improved
by at least 1% relative to the previous tick; otherwise the request is removed and
its stored amount decreases by 0.005 for Profile 1 or 0.01 for Profile 2 per good
with a nonzero luxury cap. If an active luxury request is fully fulfilled for two
consecutive ticks, its stored amount increases by the same profile-specific step,
up to the cap. The first tick has no previous fulfillment result, so it makes no
luxury request. Minimum needs remain fixed per-tick flows from the CSV, not
cumulative stock targets. The output CSV records need-fulfillment growth,
threshold decisions, and per-tick luxury requests, fulfillment, and want changes.
It also reports each requesting profile's mean fulfillment fraction across requested
goods, the citizen-count-weighted mean of those profile rates, and the lowest profile
rate. These rates are undefined (recorded as `NaN`) when no citizens have active
luxury requests; they are reporting metrics and do not affect allocation.


`./selvaria.py` executes the experiments and generates the experiment for
optimising the economy of a small alien village.

`./online_time_complexity.py` optimises for one tick for various random 
economies of different sizes. All the generated files are around 22GB, so they are 
not included (but you can generate them). 

`./coeffs.py` has the coefficients for the production units of the village economy. 
The corresponding consumption data is in `./data`. If you just run the file it will 
create the coefficient plots for those three production units (i.e. factories). 

`./utils.py` include various helper functions. 

`./generate_matrices.py` includes the code to generate random sparse matrices. 

`./plot_selvaria.py` includes the code for investment plots, as presented in the paper. 

`./plot_time.py` plots the (empirical) time complexity of solving for matrices 
of certain size. 

`./metrics.py` includes the code for humanity and other metrics. 

To compare the baseline planner with the equal-income luxury market, run:

```bash
python run_economy.py
python run_economy.py -noisy
python market_selviaria.py --ticks 1000 --output ./output/results/market-comparison.csv
```

The comparison keeps minimum-needs allocation ahead of luxury allocation. The market
uses an equal per-citizen budget for the configured `Luxury Good` requests, with its
price normalized to 1; the budget is increased until the resulting allocation would
exceed available production or inventory. This is a one-luxury-good market experiment,
not a general equilibrium price-discovery algorithm. Add `--noisy` to simulate shocks
or `--seed` to choose the random seed. The output pairs baseline and market metrics by
investment and tick, including citizens who envy another profile's bundle and citizens
whose utility is at least their utility for the average per-citizen bundle. The latter is
the comparison's equal-share proportionality measure.

