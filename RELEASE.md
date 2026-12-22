# Releasing drums-agentenv

PyPI gets the exact files we built and tested. The release workflow rebuilds nothing.

1. Build the wheel and sdist from the commit you're releasing, and test them.
2. Commit `release/SHA256SUMS-X.Y.Z`, the output of `shasum -a 256` for the two files.
3. Create a draft GitHub release for tag `vX.Y.Z` at that commit, attach the two files, then publish the release.
4. `.github/workflows/release.yml` checks the files against the sums and the tag against the version, and runs
   `twine check`. It then tests the wheel with AgentEnv 0.9.1497, 0.9.1683 and 0.9.1714. If all of that passes,
   it publishes the files to PyPI with Trusted Publishing.

A manual run of the workflow with a tag does the checks and tests only. It never publishes.

PyPI publisher: owner `Drums-Labs`, repository `drums-agentenv`, workflow `release.yml`, environment `pypi`.
