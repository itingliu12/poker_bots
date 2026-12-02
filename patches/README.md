# Local poker server integration

The server is a separate Git repository ignored by this repository. This patch
preserves the companion server changes needed by the staged bot: contribution
totals, explicit pots, legal-action bounds, settlement detection, and payout order.

Server base commit: `6fad94c72b19b05cfcad55daf34b05457c9ea03a`.

From the bot repository root, apply to an otherwise unmodified matching server:

```sh
git -C ai-poker-server apply --check ../patches/ai-poker-server-strategy.patch
git -C ai-poker-server apply ../patches/ai-poker-server-strategy.patch
```

The current local server already contains these changes. To verify that instead:

```sh
git -C ai-poker-server apply --reverse --check ../patches/ai-poker-server-strategy.patch
```

Restart the server after applying. The patch does not alter its match controller
or enforce the 100-hand limit; the bot's fixed-match objective assumes the match
ends after hand 100. The offline evaluation runner enforces its configured limit.
