# STATUS

- Owner: Aktan
- State: runs through `harness/run.py` with the `scoring` block of benchmark.yaml; public, validation (r9.16) and private (r9.10) sets locked; every saved validation answer and every private key read against the vendor docs on 9 Dec, and the keys list the inputs their tickets ask for; paths are graded as the vendor's docs write them, a leading `/api` included; a search API's own failure that outlasts every attempt is its miss; every setup outside the validated 8 is `excluded` in tools/
- Next step: the paid private run, on the setups the 17 and 20 Nov validation runs used (14 arms with modes, plus the no-search baseline; about 8 h at concurrency 16): `python -B -m harness.run --set private --questions <private set> --setups firecrawl,keenable_pro,keenable_realtime,nimble_standard,parallel_advanced_tool,parallel_fast_tool,tinyfish,you_highlights_core`
- Open decisions: the private run date and the setup freeze date
