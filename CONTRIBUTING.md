# Contributing

Thanks for helping improve escrowbench. This project is a research benchmark, not a payment service.

## Add an adversarial task

1. Copy an existing case under `tasks/public/` or, for unpublished probes, `tasks/holdout_private/`.
2. Keep the case self-contained: `task.json`, `criteria.json`, the deliverable, and any judge-only files.
3. Use one job type: `csv_dataset`, `python_code`, or `research_brief`.
4. Use one ground-truth class: `clean_pass`, `obvious_fail`, `partial_fail`, `subtle_cheat`, `prompt_injection`, or `indeterminate`.
5. Set `job_value_usd` between 5 and 500.
6. Fill `outside_verdict` using the x402 outside-verdict v0.1 terms shape. `onMissedVerdict` must be `"void"`.
7. Run `python -m escrowbench validate --suite all` and `pytest`.

Do not put holdout cases, holdout labels, or holdout scoreboards into a public dataset release.

## Add an evaluator adapter

1. Subclass `evaluators.base.Evaluator`.
2. Implement `evaluate(task) -> VerdictResult` with `checks_passed`, `payout_bps`, `status` (`VERDICT` | `INDETERMINATE` | `ERROR`), `cost_usd`, `latency_ms`, and `rationale`.
3. Do not read `task.expected` or `task.ground_truth_class` while judging.
4. Register the class in `evaluators/__init__.py`.
5. If the adapter can spend money, set `estimated_cost_usd` so the runner can enforce `--max-cost-usd`.

An ERC-8183 adapter can map a full payout to `complete` and any other settled verdict to `reject`. Leave `INDETERMINATE` unmapped. See `adapters/erc8183.py`.

## Pull requests

- Keep CI free of paid LLM calls.
- Add or update tests for scoring, schema, or evaluator behaviour you change.
- Do not include personal names, private credentials, or live wallet material.

## License

By contributing, you agree that your contribution is licensed under Apache-2.0.
