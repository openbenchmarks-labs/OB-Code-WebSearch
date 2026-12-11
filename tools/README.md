# tools

One `<tool>.yaml` file per search tool. Keeping each tool in its own file makes it easy to compare setups and open pull requests without merge conflicts.

Each file lists the tool's setups and per-search list pricing (`list_usd`). A setup with `excluded: <why, where decided, date>` stays listed but never runs; version 2 runs the 8 setups of its 17 and 20 Nov validation runs, which `STATUS.md` names, and, from the 11 Dec validation rerun, one setup each of Exa (`exa_lite`), Perplexity (`perplexity_fast_tool`), Tavily (`tavily_advanced`) and Brave (`brave`). A setup with more than one `mode` runs once per mode. A setup that runs with fetch also lists its per-fetch list price (`fetch_usd`), billed for each fetch the vendor answered without an error, and, with `fetch_bills_empty: true`, for each fetch the vendor answered with HTTP 2xx but no usable page.

`pricing.answer_usd` is what one answer costs at the vendor. The runner holds the model's `answer_usd.max` in `harness/config.yaml` plus the setup's `max` before each paid answer, so a run never starts an answer the budget cannot cover. `expected` is the list price times the searches and fetches a saved validation run billed per answer; a setup with no saved run counts 5 searches, and 5 fetches in its fetch mode. Either way it is averaged over the setup's modes. `max` is the most the harness limits let an answer bill: `max_turns` searches when the vendor bills empty results (`bills_empty: true`), else `max_searches`, plus `max_fetches` fetches.

To add or update a tool: edit `tools/<tool>.yaml`, run the offline `selftest`, and open a pull request.
