# tag_bot.py
"""
A tight aggressive (TAG): few hands, played hard. Settings: TAG in style_bot.py.

    python feature/opponent_model/creating_bot/tag_bot.py [PLAYER_ID] [--url URL] [--seed N]
"""

from style_bot import TAG, main

if __name__ == "__main__":
    main(TAG, "tag-bot-1")
