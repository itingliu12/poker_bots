# tight_passive_bot.py
"""
A tight passive (nit): very few hands, rarely bets. Settings: TIGHT_PASSIVE in style_bot.py.

    python feature/opponent_model/creating_bot/tight_passive_bot.py [PLAYER_ID] [--url URL] [--seed N]
"""

from style_bot import TIGHT_PASSIVE, main

if __name__ == "__main__":
    main(TIGHT_PASSIVE, "tight-passive-bot-1")
