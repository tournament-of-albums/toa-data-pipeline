# toa-data-pipeline

This is the data pipeline for the Tournament of Albums (toa).

Results of tournament matches are dropped into an S3 bucket, which triggers the pipeline. The endpoint is a set of DynamoDB tables which serve the toa API.  

The main point of the pipeline is to apply the scoring algorithm to generate a score for each album.

## Happy path

```mermaid
flowchart TD
    U[New result JSON in results/unprocessed/] --> W[results-watcher]
    W --> I

    subgraph SM["State machine"]
        I[pipeline-initializer]
        I --> N
        I --> R
        N[names-consolidator]
        R[results-consolidator]
        N --> S[scores-updater]
        R --> S
        S --> E[scores-enricher]
        E --> ST[statistics-builder]
        E --> V[viz-builder]
        ST --> D[dynamodb-writer]
        V --> D
        D --> F[pipeline-finalizer]
    end
```

See [state-machine](state-machine/) for the full flow, including the error paths.

## Lambdas

- **[results-watcher](results-watcher/)** — S3 trigger; starts the state machine on a new upload.
- **[pipeline-initializer](pipeline-initializer/)** — first state-machine step; validates and normalizes input.
- **[names-consolidator](names-consolidator/)** — merges new name JSONs into `names.parquet`, auto-generating short names.
- **[results-consolidator](results-consolidator/)** — merges new result JSONs into `results.parquet`. Redactions are also handled here.
- **[scores-updater](scores-updater/)** — generates scores for each unscored date.
- **[scores-enricher](scores-enricher/)** — adds `rank` / `is_new` / `score_delta` columns.
- **[statistics-builder](statistics-builder/)** — computes global summary statistics.
- **[viz-builder](viz-builder/)** — builds the score-history visualization dataset (largest connected component).
- **[dynamodb-writer](dynamodb-writer/)** — writes the Parquet outputs to the DynamoDB tables.
- **[pipeline-finalizer](pipeline-finalizer/)** — terminal step; logs success or failure.

## Development

Tests live in [`tests/`](tests/), one subdirectory per Lambda. Each Lambda directory holds
only what the function needs at runtime, because Terraform zips it verbatim.

```bash
make test     # pytest
make lint     # black --check, isort --check, flake8
make check    # lint, then test
make format   # isort, black
```

Imports are wired in `pyproject.toml` under `[tool.pytest.ini_options] pythonpath` — it
puts the shared layer and each tested Lambda directory on `sys.path`, so tests import by
bare module name and no `conftest.py` is needed. Running the tests requires
[toa-lambda-layer-common](https://github.com/tournament-of-albums/toa-lambda-layer-common) checked out
alongside this repo.

## Related projects

These live in their own repositories.

- [toa-lambda-layer-common](https://github.com/tournament-of-albums/toa-lambda-layer-common) — shared layer attached to every Lambda here: logging, column names, S3 paths.
- [toa-lambda-match-score](https://github.com/tournament-of-albums/toa-lambda-match-score) — computes the album scores from whole matches, invoked by scores-updater once per date being scored.
- [toa-api](https://github.com/tournament-of-albums/toa-api) — read-only API serving the DynamoDB tables dynamodb-writer populates.

