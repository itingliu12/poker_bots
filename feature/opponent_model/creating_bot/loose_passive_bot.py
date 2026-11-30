# loose_passive_bot.py
"""
A loose passive (calling station): many hands, mostly checks and calls. Settings: LOOSE_PASSIVE in style_bot.py.

    python feature/opponent_model/creating_bot/loose_passive_bot.py [PLAYER_ID] [--url URL] [--seed N]
"""

from style_bot import LOOSE_PASSIVE, main

if __name__ == "__main__":
    main(LOOSE_PASSIVE, "loose-passive-bot-1")
