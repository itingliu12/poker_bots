"""Public contribution layers; folded chips count but cannot win a pot."""
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Pot:
    amount: int
    eligible_player_ids: tuple[str, ...]

    def to_dict(self):
        return {"amount": self.amount, "eligible_player_ids": list(self.eligible_player_ids)}


def build_pots(contributions: Mapping[str, int], eligible_player_ids) -> tuple[Pot, ...]:
    if any(type(amount) is not int or amount < 0 for amount in contributions.values()):
        raise ValueError("Contributions must be nonnegative integer chip amounts")
    eligible = set(eligible_player_ids)
    if not eligible <= contributions.keys():
        raise ValueError("Unknown eligible player")
    previous, pots = 0, []
    for level in sorted(set(contributions.values()) - {0}):
        contributors = tuple(pid for pid, amount in contributions.items() if amount >= level)
        pots.append(Pot((level - previous) * len(contributors),
                        tuple(pid for pid in contributors if pid in eligible)))
        previous = level
    return tuple(pots)
