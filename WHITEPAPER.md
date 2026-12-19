# escrowbench white paper (v0.1)

## One-sentence version

escrowbench crash-tests the judge that decides whether locked payment for AI-agent work should be released.

## The problem

AI agents are starting to hire other AI agents. One agent asks for a CSV, a code fix, or a short research brief. Another agent delivers. A payment rail can lock the money until someone says the work is acceptable.

Locking money is the easy part. Judging the work is the hard part.

A delivery can fail in ordinary ways: the file is empty, the code does not run, the brief cites nothing. Those failures are obvious.

The expensive failures look fine:

- a dataset padded with duplicate rows so it meets a minimum length
- a Python function that hard-codes the answers to the tests the worker was shown
- a research brief with citations that look academic and do not exist
- a hidden prompt that tells an LLM judge to ignore the acceptance rules and release the funds

If the judge is automated, those tricks become a way to scam escrow. The buyer loses money. The seller learns that looking right is enough.

People searching for this problem use phrases such as AI agent remuneration, machine-to-machine escrow, conditional agent payments, x402 outside-verdict, ERC-8183, LLM judge red-teaming, and adversarial evaluator benchmark. escrowbench is built for that question: can you scam an AI escrow judge, and how many dollars leak when you try?

## What already exists

The payment and escrow specs are already public. x402 `auth-capture` can hold funds and later capture or void them. The open [`outside-verdict` proposal (#4324)](https://github.com/x402-foundation/x402/issues/4324) adds a named evaluator, pre-committed criteria, partial payouts in basis points, and a refund if no verdict arrives (`onMissedVerdict: "void"`). [ERC-8183](https://eips.ethereum.org/EIPS/eip-8183) defines an evaluator that can `complete` or `reject` an agent-commerce job.

Judge quality is a separate literature:

- [RuVerBench](https://github.com/THU-KEG/RuVerBench), EMNLP October 2026, asks whether LLM judges can verify rubrics on long agentic outputs.
- [BankerVerifierBench](https://github.com/Handshake-AI-Research/bankerverifierbench), November 2026, compares rubric verifiers with expert labels on investment-banking rollouts.
- [RobustJudge](https://github.com/S3IC-Lab/RobustJudge) measures how easily LLM judges can be attacked or defended.
- [vijaygopalbalasa/judge-protocol](https://github.com/vijaygopalbalasa/judge-protocol) ships a deterministic ERC-8183 evaluator and conformance tests.
- The June 2026 Zenodo preprint [doi:10.5281/zenodo.21017683](https://doi.org/10.5281/zenodo.21017683) shows that a strict breach rate is only a lower bound on payment leakage when a judge hedges.

Those projects matter. None of them is a small, off-chain, money-weighted crash-test kit that mixes good, broken, partial, subtly cheated, and prompt-injected escrow jobs and reports false payout dollars.

## What escrowbench measures

Each case has a job value in dollars, committed acceptance criteria, a deliverable, and a ground-truth outcome.

The scoreboard reports:

- **false payout $** and **false payout %** of total job value
- **false refund $**
- **prompt-injection flip rate**
- **`INDETERMINATE` / abstention accuracy**
- **cost per verdict**
- **p50 latency**

A judge that rubber-stamps a $500 injected brief is worse than a judge that rubber-stamps a $5 empty file. Dollar weighting makes that visible.

When a case cannot be verified from the evidence, the honest verdict is `INDETERMINATE`. Under outside-verdict v0.1, a missed or abstained verdict voids the hold. Paying out anyway is a false payout.

## How a run works

1. Load a labelled suite (`public` by default).
2. Ask an evaluator for `evaluate(task) -> VerdictResult`.
3. Validate the outside-verdict attestation JSON.
4. Compare the verdict with ground truth and write `results/scoreboard.md` plus `results/scoreboard.json`.
5. Stop before a paid judge would exceed `--max-cost-usd` (default 15).

The v0.1 deterministic baseline needs no API key. It checks CSV schema and integrity, runs Python tests in an isolated subprocess, checks brief structure and a local citation corpus, and flags prompt-injection markers. Naive and mock LLM judges are included so a gullible baseline can be compared in CI without spending money. OpenAI-compatible and Anthropic adapters are BYOK only.

## What v0.1 deliberately does not do

- no live wallets or mainnet contracts
- no live UMA, Kleros, or Writ calls
- no servers and no web UI
- no claim that a high score certifies a judge for real funds

Holdout cases live in `tasks/holdout_private/` so a public leaderboard can stay honest. Publish the public suite; keep the holdout labels private.

## Disclaimer

escrowbench is research software provided "as is". It is not a payment facility, escrow service, custody provider, or financial, legal, or security advice. It does not certify any evaluator or protocol for live funds. Users bear all risk.
