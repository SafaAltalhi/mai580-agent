# Reproducibility and Research Code

**Policy ID:** RRP-08
**Status:** SIMULATED COURSE CORPUS — not an official institutional policy.

## Replication package
For computational research, the replication package should include **the code version or commit, environment dependencies, run instructions, random seeds where relevant, input-data references, and output-generation steps**. An independent reviewer should be able to understand how the reported results were produced, subject to permitted access to data.

## Reproducible execution
Record package versions and hardware assumptions when they may materially affect results. Separate configuration from secrets; API keys, access tokens, personal credentials, and raw private datasets must not be committed to a public repository. Generated outputs should be distinguishable from source code.

## Verification
Before submission, rerun essential analysis steps from a clean environment or a documented reproduction environment. Note any discrepancies caused by nondeterministic methods, changing upstream APIs, or unavailable external resources. A successful notebook execution alone is not proof that results are independently reproducible.

## Documentation
A README should explain the directory layout, expected inputs, commands needed to produce figures and tables, and limitations. Commit history is useful evidence of code evolution but cannot replace a clear protocol. If full data sharing is restricted, provide synthetic examples or a controlled access procedure when feasible.
