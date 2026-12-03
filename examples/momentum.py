"""An example strategy for `edgecheck rules`.

Hold the names whose price is above their 50-day average, equally weighted.
A strategy file defines weights(prices) -> DataFrame (floats or booleans), or
generate_signals(prices) -> (entries, exits). `prices` is a DataFrame of
adjusted closes, one column per ticker. Take a second argument to also get
data.open, data.high, data.low and data.volume.
"""


def weights(prices):
    return prices > prices.rolling(50).mean()
