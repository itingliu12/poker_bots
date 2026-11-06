# Poker Bots

## Equity

**Equity** is the expected share of the pot a hand wins against an opponent's range, assuming the hand is played to showdown. A win counts fully and a tie counts as half:

$$
\text{Equity} = P(\text{Win}) + \frac{P(\text{Tie})}{2}
$$

- `P(Win)`: probability our hand beats the opponent's hand at showdown.
- `P(Tie)`: probability our hand and the opponent's hand tie (the pot is split).
