# v5.0 research roadmap

- Keep Sprint 05 as experimental baseline; do not promote Sprint 06.
- Audit data and checkpoint provenance before distributing weights.
- Add held-out arithmetic, Chinese, English and executable code tests; avoid overlap and tune only on validation data.
- Require actual generation correctness, multilingual non-regression and multiple seeds before candidate promotion.
- Separate the 1.24M experimental model from the proposed 7B logical architecture. Count independent parameters and report active parameters separately.
- Validate long-context retrieval and memory usage before claiming 256K context support.
- Run matched community-model evaluations and record exact configurations.
- Configure self-hosted CI only after confirming runner registration and security. Public-repository untrusted pull requests must not execute on a personal self-hosted runner.
- Publish v5.0 only after explicit release criteria are met.
