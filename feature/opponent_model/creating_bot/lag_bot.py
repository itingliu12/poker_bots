# lag_bot.py
"""
A loose aggressive (LAG): plays many hands, bets and raises often. Settings: LAG in style_bot.py.

    python feature/opponent_model/creating_bot/lag_bot.py [PLAYER_ID] [--url URL] [--seed N]
"""

from style_bot import LAG, main

if __name__ == "__main__":
    main(LAG, "lag-bot-1")
