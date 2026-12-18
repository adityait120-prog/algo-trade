from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SymbolSpec:
    symbol: str
    tick_size: float
    tick_value: float
    point: float
    volume_min: float
    volume_max: float
    volume_step: float

    def __post_init__(self):
        numeric_values = (
            self.tick_size,
            self.tick_value,
            self.point,
            self.volume_min,
            self.volume_max,
            self.volume_step,
        )

        if not self.symbol:
            raise ValueError("Symbol cannot be empty")

        if not all(math.isfinite(v) for v in numeric_values):
            raise ValueError("Symbol specifications must be finite")

        if any(v <= 0 for v in numeric_values):
            raise ValueError("Symbol specifications must be positive")

        if self.volume_min > self.volume_max:
            raise ValueError("Minimum volume cannot exceed maximum volume")


# Values verified from your XM MT5 GOLD symbol properties.
XM_GOLD_SPEC = SymbolSpec(
    symbol="GOLD",
    tick_size=0.01,
    tick_value=1.0,
    point=0.01,
    volume_min=0.01,
    volume_max=50.0,
    volume_step=0.001,
)