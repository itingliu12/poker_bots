# experiment_config.py
"""
Experiment settings, loaded from a JSON file such as configs/heads_up.json:

    {
      "experiment_id": "heads_up_model_vs_no_model",
      "description": "What this experiment tests",
      "seats": [
        {"strategy": "team_bot"},
        {"strategy": "raise_bot", "label": "raiser_30", "params": {"raise_chance": 0.3}}
      ],
      "num_seeds": 20,
      "base_seed": 1,
      "hands_per_game": 100,
      "starting_stack": 1000,
      "small_blind": 10,
      "big_blind": 20,
      "rotate_seats": true
    }

Each seed is one deck sequence. With rotate_seats every seed is played once per
seating (seats shifted by one each time), so every strategy plays every seat
with the same cards. Defaults for stack and blinds match the server
(app/server.py: 1000 chips, 10/20 blinds).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


@dataclass
class SeatConfig:
    strategy: str
    label: str = ""  # name used in results; defaults to the strategy name
    params: dict = field(default_factory=dict)

    @property
    def group(self):
        return self.label or self.strategy


@dataclass
class ExperimentConfig:
    experiment_id: str
    seats: list
    description: str = ""
    num_seeds: int = 10
    base_seed: int = 1
    hands_per_game: int = 100
    starting_stack: int = 1000
    small_blind: int = 10
    big_blind: int = 20
    rotate_seats: bool = True

    def __post_init__(self):
        self.seats = [s if isinstance(s, SeatConfig) else SeatConfig(**s) for s in self.seats]

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists() and (CONFIG_DIR / path).exists():
            path = CONFIG_DIR / path
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self):
        return asdict(self)

    def validate(self, known_strategies=None):
        """Raise ValueError describing every problem found."""
        problems = []
        if not self.experiment_id or any(c in self.experiment_id for c in '\\/:*?"<>|'):
            problems.append("experiment_id must be a non-empty folder-safe name")
        if len(self.seats) < 2:
            problems.append("at least two seats are needed")
        if len(self.seats) > 20:
            problems.append("the server seats at most 20 players")
        for name in ("num_seeds", "hands_per_game", "starting_stack", "small_blind", "big_blind"):
            if getattr(self, name) < 1:
                problems.append(f"{name} must be at least 1")
        if self.small_blind > self.big_blind:
            problems.append("small_blind must not exceed big_blind")
        if known_strategies is not None:
            for seat in self.seats:
                if seat.strategy not in known_strategies:
                    problems.append(f"unknown strategy {seat.strategy!r}")
        if problems:
            raise ValueError("; ".join(problems))

    def player_ids(self):
        """One unique player id per seat (in config order): the seat's group
        name, numbered when several seats share it."""
        ids, counts = [], {}
        for seat in self.seats:
            counts[seat.group] = counts.get(seat.group, 0) + 1
            n = counts[seat.group]
            ids.append(seat.group if n == 1 else f"{seat.group}-{n}")
        return ids

    def games(self):
        """(game_id, seed, rotation) for every game, in play order."""
        rotations = len(self.seats) if self.rotate_seats else 1
        for i in range(self.num_seeds):
            seed = self.base_seed + i
            for r in range(rotations):
                yield f"s{seed}-r{r}", seed, r

    def seating(self, rotation):
        """[(player_id, SeatConfig)] in table order for one rotation."""
        pairs = list(zip(self.player_ids(), self.seats))
        r = rotation % len(pairs)
        return pairs[r:] + pairs[:r]
