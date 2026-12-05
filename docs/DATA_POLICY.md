# External training data policy

Use only sources with documented permission for the intended training and distribution. This project is independent, not affiliated with any model provider. No private conversations, credentials or personal data in public repository or Actions artifacts.

For each external dataset record: source/provider and model version (if applicable), source URL, collection date, applicable terms/license and intended permitted use, dataset SHA-256, synthetic-data flag, provenance reviewer, privacy review and validation status. Keep raw data out of the public repository until cleared.

DeepSeek consumer and open-platform terms consulted 2026-12-05 permit training other models, subject to their terms and applicable law. Review the actual service/model terms again before collection and publication; label synthetic content and check accuracy. OpenAI consumer terms restrict using outputs to develop models competing with OpenAI; do not use ChatGPT outputs as training targets for such models. Prefer authorized open datasets and independent verified labels.

Sources:
- https://cdn.deepseek.com/policies/en-US/deepseek-terms-of-use.html
- https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html
- https://openai.com/policies/terms-of-use/

Evaluation requirements: deduplicate by source and normalized content; separate train/validation/test by task family where practical; check arithmetic with exact reference results, benign code with isolated executable tests, and factual labels against independent references. Quarantine disputed or unverifiable labels. Agreement between two models is not ground truth. Record language balance and real-task correctness before promotion. No external teacher dataset has been imported by this change.
