"""Corporate-action-robust price reconstruction shared by every pipeline stage.

The raw close is replaced by a proxy built from the capped daily returns:

    close_clean[t] = first_valid_close * prod_{s <= t} (1 + clip(r[s], -cap, +cap))

``first_valid_close`` is each ticker's own first non-NaN close, not the close on
the panel's first date. Anchoring on the first panel date turned every ticker
without a price on 2010-01-04 into an all-NaN column (186 of 824 feature-panel
tickers, including the ETFs behind corr_XLC and corr_XLRE).

Late and early listers are handled identically. ``pct_change`` is NaN on a
ticker's first valid day (its predecessor is NaN) and on every earlier day;
``fillna(0)`` makes the growth factor 1 through that day, so the cleaned close
equals the actual close on the first valid day and evolves by the clipped
returns afterwards. Dates before the first valid close are set back to NaN, so
nothing is back-filled into the pre-inception period.
"""

import pandas as pd


def reconstruct_clean_prices(close_w: pd.DataFrame, cap: float) -> tuple:
    """Rebuild a clean price panel by compounding clipped returns.

    Args:
        close_w: (date x ticker) raw close prices.
        cap: symmetric absolute cap on the daily return (0.50 = +/-50%).

    Returns:
        close_clean: (date x ticker) cleaned close, NaN wherever close_w is NaN.
        r_clean: (date x ticker) the clipped daily returns.
        clipped: (date x ticker) boolean mask of the cells that were clipped.
    """
    r_raw = close_w.pct_change(fill_method=None)
    clipped = r_raw.abs() > cap
    r_clean = r_raw.clip(lower=-cap, upper=cap)

    first_valid_close = close_w.bfill().iloc[0]            # ticker -> first non-NaN close
    growth = (1.0 + r_clean.fillna(0.0)).cumprod()
    close_clean = growth.multiply(first_valid_close, axis="columns")
    close_clean[close_w.isna()] = float("nan")             # listing gaps, pre-inception, delisting
    return close_clean, r_clean, clipped
