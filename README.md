# open loop in natura economic planning
An initial implementation of "open loop in natura economic planning". Note that
this is not your standard "data - train - validate - test" machine learning code, the
topic of the paper is very different, and the purpose of the experiments is to showcase
feasibility, rather then benchmark vs a previous method (which does not exist). 

All the generated data for the plots is in `./plot_data`. All data required for the 
village experiment is in `./data/`. The random generated matrices are missing, but
(a) they can be generated using `./generate_matrices.py` (b) they are 22GB. 

The rows in `data/selveria_profiles.csv` define minimum needs per citizen profile.
`data/selviaria_luxury_profiles.csv` defines each profile's maximum luxury wants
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
The planner maximizes minimum-needs fulfillment subject to inventory and labor
bounds. When full minimum needs cannot be met, luxury requests are refused. Otherwise,
workers are considered in ascending order of the total quantity they request across
luxury goods; the planner accepts as many lower-request workers as resources allow and
refuses the remaining requests. Refused workers still receive minimum-needs
allocations but do not work that tick, so labor bounds are scaled by the share of
workers whose requests were accepted. Accepted workers' requests are not scaled.
Accepted and refused worker counts are returned with the adjusted requests.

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

