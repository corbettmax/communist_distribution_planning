"""Economy experiment entry point."""

from experiments.run_economy import *  # noqa: F403
from experiments.run_economy import (
    _advance_luxury_wants,
    _luxury_request_fulfilled,
    _need_fulfillment_growth,
    _need_growth_threshold_met,
    _next_luxury_request_rate,
)

if __name__ == "__main__":
    main()
