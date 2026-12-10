# Results

One YAML per run, arm and round: `results/<run>/<arm>/round-NN.yaml`. Each holds the gate decision,
routine pass@k, checkpoint hash and step metrics, plus milestone and probe results when scheduled.
Rejected rounds and stopped arms are written too. Raw per-sample data lives in the run's hash-chained
ledger (`runs/<run>/ledger/`, verify with `rsi-lab ledger verify runs/<run>`).
