# Publishing the repository

Target account: [MahdiKhorrami](https://github.com/MahdiKhorrami).
Suggested repository: `driving-data-engine`.

The source is prepared as a local Git repository. Publishing still requires
an authenticated GitHub connection. Never paste passwords or access tokens
into a notebook, source file, screenshot or chat.

Before publishing:

```bash
git status --short
git diff --cached --stat
python -m unittest discover -s tests -v
```

Check that only code, documentation, configuration and authored integration
fixtures are staged. Raw data, weights, credentials, runs and local caches are
excluded by `.gitignore`. Preserve the explicit pending-experiment status;
do not replace it with invented model scores.

If using the GitHub CLI on your own machine after installing it:

```bash
gh auth login --web --git-protocol https
gh repo create MahdiKhorrami/driving-data-engine --public --source . --remote origin --push
```

That command publishes a new public repository suitable for portfolio review.
Use `--private` instead if you want to review it privately first. If the remote
already exists, inspect it before adding a remote or pushing; do not overwrite
existing history or force-push.

Suggested description:

> Automotive ML data engine: VLM-assisted annotation, human review, detector training, and reproducible serving benchmarks.

After pushing, inspect the Actions run. Its container and Linux checks must
actually pass before describing CI as verified. Real experiments should be
added in subsequent commits with frozen manifests, environment details and
raw metric summaries. Store large weights/datasets outside ordinary Git and
link only artifacts their terms allow you to share.
