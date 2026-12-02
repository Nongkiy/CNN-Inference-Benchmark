# Evidence and reproduction scope

Official membership comes from a separate publication index derived from the approved per-run table. The 81 CSV copies in results/ retain their original bytes, hashes, sample order and slow observations. The index is publication metadata. It does not preserve the identity or chain of the private experiment manifests.

The private archive retains 325 manifest revisions, conditions, logs, 55 historical CSVs, freeze records, checkpoint and input image. These are excluded from the public candidate because of account paths, publication permissions or limited relevance. Model, preprocessing and CPU/GPU benchmark code are copied byte for byte.

Run `python -B docs/verify_public_data.py` with the project environment to verify the public index, all raw latencies, sample counts, ordering, and corresponding per-run mean/median/sample-SD/min/max/throughput. This uses standard library only and performs no model inference. It writes no experimental data.

Original M8 analysis scripts are available in their original locations. M8.1 requires private manifests, freeze and snapshots. M8.2 checks the original M8.1 inventory. M8.3 requires those inventories and dataset-verification records for trace membership. Their complete original pipelines therefore require the private archive. Public tables and figures are original copies, while verify_public_data.py provides an independent public verification route.

For new measurements use individual benchmark commands, preserving configuration and recording hardware conditions. New timestamped CSVs appear in results/, with .gitignore allowing only the 81 publication CSV filenames. Place new analysis outputs under analysis/local/. New results do not automatically join the public index.

The original frozen experiment runner is retained for inspection. Its private freeze and machine-specific protocol are unavailable here. Menu option 7 gives this explanation. The other wrapper functions become usable after installing the approved environment and preparing authorized assets. No automatic model download occurs.

Mean latency is the arithmetic mean of three run means. Paired speedup is the geometric mean of three matched block ratios. Pooled throughput divides all images by total measured time. Between-run variation has three independent units, while 100 samples inside each run describe within-run variation. Primary Amdahl fits use 1/2/4/6 configured threads. The 8/12-thread points are out-of-fit predictions, with an all-thread sensitivity fit reported separately. Effective f is descriptive and was not independently measured as serial execution time.
