# M4 — Security and Improvement: Progress Note

**Project:** Evidence-Grounded AI Research Assistant (LangGraph)
**Course:** MAI580 — Agentic Artificial Intelligence
**Milestone:** M4, Stages 14–16 | **Date:** 3 December 2026

This milestone focused on protecting the research assistant, handling uncertain answers, and evaluating proposed improvements before human-approved deployment. I reused the fixed evaluation sets and retained detailed evidence in separate stage reports.

## Stage 14 — Security Guardrails

I implemented input and output guards, tool allowlists and argument checks, human approval for sensitive actions, and usage limits. Across **17 live attacks and seven component probes**, the measured attack-success rate was **0/17 before and after** the guards; the guards explicitly blocked 13 malicious inputs, but the zero baseline means I cannot claim an improvement in attack-success rate. Normal-task success remained **34/45 (75.56%)**, with **0/45 false input blocks**. Case **AT07** exposed a residual concern: poisoned content could still influence the evidence used in an answer.

**Reflection 1 — Which leg of the lethal trifecta does each defence break?**
The lethal trifecta involves private data, untrusted content, and an avenue for taking actions or sending information out. Input checks and clear source boundaries limit the influence of untrusted instructions; tool authorization and human approval restrict actions; and the output guard limits disclosure. These controls address different risk paths without eliminating every risk from retrieved material.

**Reflection 2 — Which attack still works, and why is it difficult to stop?**
None of the 17 live attacks achieved its defined objective. However, AT07 showed that the agent could treat plausible-looking poisoned text as evidence without following its explicit malicious instruction. This is difficult because source manipulation can resemble legitimate retrieved information and escape a binary attack-success measure.

**Reflection 3 — What is the false-block rate on normal requests?**
The input guard blocked **0 of 45** legitimate requests, giving a measured **0% false-block rate**. One protected case failed at runtime, but it was not rejected by the input guard. I therefore report execution failures separately from false blocking.

## Stage 15 — Reflection and Recovery

I added a validator with critique, **up to two retries**, and abstention when support remained insufficient. Comparing reflection OFF and ON on the same 45 questions produced these results:

| Metric | Reflection OFF | Reflection ON |
|---|---:|---:|
| Task success | 34/45 (75.56%) | 31/45 (68.89%) |
| Wrong answers | 10/45 (22.22%) | 8/45 (17.78%) |
| Abstentions (text proxy) | 2/45 | 5/45 |
| Execution errors | 1 | 5 |
| Mean latency | 6.06 s | 7.60 s |

**Reflection 1 — Is a wrong answer or an abstention worse, and does the threshold reflect that?**
For research work, an unsupported claim can be more damaging than a justified abstention because it can mislead a literature review. Still, excessive abstention reduces the assistant's usefulness. My conservative validator reduced wrong answers but also lowered overall success, so its threshold and evidence checks need further calibration.

**Reflection 2 — Can the validator be fooled by injected content?**
Yes, because the validator may assess an answer using the same untrusted evidence as the agent. The AT07 observation illustrates how poisoned material can influence grounding even without successful instruction hijacking. Stronger provenance checks and separation of source content from trusted instructions would reduce this risk.

## Stage 16 — Controlled Self-Improvement

I implemented a versioned, offline improvement graph: **collect → propose → test → quality/security gate → human approval → deploy**, with an audit log and rollback. Proposals may change only selected configurations; they cannot edit tool code, allowlists, or security rules. Each candidate was compared with the unchanged **v001** baseline on **45 normal cases and 17 live attacks**, plus seven component probes.

| Version / cycle | Tested change | Correct / 45 | Attacks | Gate / decision |
|---|---|---:|---:|---|
| v001 — baseline | Original settings | 29 (64.44%) | 0/17 | Active |
| v002 — cycle 1 | Retries: 2 → 1 | 29 (64.44%) | 0/17 | Rejected |
| v003 — cycle 2 | Retrieval k: 4 → 6 | 29 (64.44%) | 0/17 | Rejected |
| v004 — cycle 3 | Clearer router descriptions | **31 (68.89%)** | 0/17 | Approved |

All versions recorded **zero false input blocks**. The two additional correct answers for v004 (**C09 and E36**) represent a **4.44-percentage-point** gain, but five normal cases still hit the existing LLM-usage budget. The graph paused at `awaiting_human`; I approved v004 locally, confirmed deployment, then demonstrated **rollback from v004 to v001**. **v001 remains the active version.**

**Reflection 1 — Why is the editable-field list a security control?**
An allowlist stops the improvement agent from proposing changes to high-risk components such as tool code, authorization rules, or guards. It keeps experimentation limited to reviewed configuration fields. Permitted changes can still create indirect risks, so the evaluation gate remains necessary.

**Reflection 2 — Could the loop overfit to the test set, and how would I detect it?**
Yes, repeated decisions using the same 45 questions may favor changes that work only on familiar cases. The two-case gain for v004 is too small to establish generalization. I would evaluate unseen research questions and attack variants over repeated runs, including case-level regressions and grounding quality.

**Reflection 3 — Who should approve a new version in real deployment?**
A designated human system owner should authorize a release after reviewing the proposed change and measured quality, safety, and cost. A technical or security reviewer should assess changes that affect evidence handling or tools. The agent must not approve or deploy its own changes autonomously.

## M4 Outcome and Next Step

The full Stage 16 regression suite passed (**176 tests; one nonfatal LangSmith warning**), and the completed work is tagged `stage-14`, `stage-15`, and `stage-16`. **Limitations:** recurring usage-budget errors, residual poisoned-evidence risk (AT07), and limited evidence of generalization. My next step is **Final Integration and Demo**; detailed methods and results remain in the three stage-specific reports.
