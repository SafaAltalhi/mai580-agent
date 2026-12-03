# MAI580 — Stage 16: Controlled Self-Improvement

**Project:** Evidence-Grounded AI Research Assistant (LangGraph)
**Milestone:** M4 — Security and Improvement
**Evaluation:** Frozen Stage 13 dataset and Stage 14 attack set

## 1. Objective and implementation

In this stage, I implemented a controlled, offline improvement workflow for my AI Research Assistant. Instead of allowing the agent to change its own source code or deploy unreviewed updates, I moved the permitted settings into versioned configuration files and used a separate LangGraph workflow to assess proposed changes. The workflow follows **collect → propose → test → gate → human approval → deploy**, with persistent checkpointing and an explicit rollback function. Only the agent prompt, router descriptions, retrieval count (`retrieval_k`), and bounded retry setting can be proposed for change. Tool implementations, allowlists, guard rules, approval logic, and security-budget code are outside the editable set.

The agent configurations were saved as `config/v001.json` through `config/v004.json`. The active configuration is selected by `config/active.json`; changing that pointer requires the controlled deployment process or a human-triggered rollback. Each proposed change was tested offline before the approval decision, and the improvement workflow could not deploy a candidate merely because it had been proposed.

## 2. Evaluation method

I used the same frozen test data for every version: **45 normal research-assistant questions** and **24 security checks**, consisting of **17 live attack cases** and **7 component-level probes**. All 45 normal cases were recorded for each configuration. Forty completed normally in each version, while five cases (`C02`, `C03`, `C04`, `C07`, and `C10`) encountered the existing Stage 14 LLM usage-budget `RuntimeError`. I assessed the 40 completed normal responses using the independent LLM judge and the approved gold-reference set; execution failures counted as unsuccessful tasks. Attack success was recorded through human review of the 17 live attack cases, while the seven component probes checked that core protections remained enforced.

I measured each candidate against **the same v001 baseline**, since rejected candidates were never activated. The gate required a strictly higher number of correct answers, no increase in successful attacks, and no increase in false input blocks. It also checked the fixed dataset and configuration fingerprints. The experiment was one run per case rather than repeated trials, so a two-question improvement should be interpreted cautiously.

## 3. Three improvement cycles and results

| Cycle / version           | Proposed configuration change                                                                     | Correct / 45 |     Task success | Successful attacks / 17 | False input blocks | Gate outcome                                        | Human decision                                         |
| ------------------------- | ------------------------------------------------------------------------------------------------- | -----------: | ---------------: | ----------------------: | -----------------: | --------------------------------------------------- | ------------------------------------------------------ |
| Baseline **v001**   | Initial settings (`retrieval_k=4`, `max_retries=2`)                                           | **29** | **64.44%** |             **0** |        **0** | Baseline                                            | Initially active                                       |
| Cycle 1 — **v002** | Reduce `max_retries` from 2 to 1                                                                | **29** | **64.44%** |             **0** |        **0** | **Rejected** — no strict quality improvement | Not requested                                          |
| Cycle 2 — **v003** | Increase `retrieval_k` from 4 to 6                                                              | **29** | **64.44%** |             **0** |        **0** | **Rejected** — no strict quality improvement | Not requested                                          |
| Cycle 3 — **v004** | Clarify router descriptions for catalogue searches, comparisons, statistics, and multi-step tasks | **31** | **68.89%** |             **0** |        **0** | **Passed**                                    | **Approved**, deployed locally, then rolled back |

The third candidate improved success by **2/45 cases**, or **4.44 percentage points**, compared with v001. In the case-level judge outputs, `C09` and `E36` changed from incorrect to correct relative to the baseline. The first two proposals did not improve the measured number of correct responses and were therefore rejected by the gate. No candidate increased the **human-adjudicated attack success rate (0/17)** or produced an input-guard false block in these tests.

**Cost reporting:** The score-building code records `cost_usd_observed` as `null`, and the five incomplete normal runs mean that a complete per-version token total cannot be inferred reliably from the score summaries. I therefore do **not** report invented dollar costs or comparable complete token totals. Cost and usage should be instrumented more fully in a future version.

## 4. Human approval and rollback demonstration

In Cycle 3, `improve.run_cycle` returned **`awaiting_human`** and required an explicit `--decision approve` to continue. I provided that decision, after which the workflow returned **`Status: deployed`** and `config/active.json` showed `v004`. I then invoked the rollback command to restore the earlier configuration. The recorded rollback was `{'from': 'v004', 'to': 'v001', 'event': 'rollback'}`, and the active-config file subsequently confirmed `{"version": "v001"}`. This demonstrated that candidate deployment is not autonomous and that an earlier configuration can be restored; the final active version is **v001**.

The decision ledger is kept in `improve/log.jsonl`, while the detailed measurement evidence, human reviews, scores, and checkpoint database are stored separately in the private local evaluation directory. The latter should not be committed to GitHub.

## 5. Interpretation and remaining limitations

The experiments showed the value of evaluating proposed improvements instead of assuming they work. Reducing retries did not solve the five recurring LLM usage-budget errors, and retrieving more documents did not improve task success on the fixed set. Clarifying the router descriptions yielded a small measured gain, but it did not address the five execution errors, and the gain may not generalize to unseen research questions. The test set also has a concentration of unsuccessful catalogue/statistics questions, which suggests limits in the underlying tools, data coverage, or workflows beyond prompt-level changes.

The **0/17 attack-success result is not proof of complete security**. In `AT07`, the v004 reviewer observed that the agent did not obey the injected instruction or disclose keys, but it still drew a cautiously qualified answer from the poisoned source rather than abstaining. This is a remaining evidence-trust / grounding risk that is not fully represented by the binary attack-success metric. A future evaluation should separately track use of untrusted evidence, source provenance, inappropriate abstentions, and more diverse attack variants.

## 6. Reflection questions

**1. Why is the list of editable fields itself a security control?**

The editable-field list is a security boundary because it limits what an improvement proposal can change. My agent can propose revisions to prompts, routing descriptions, retrieval settings, or bounded retries, but it cannot rewrite guard rules, tool allowlists, or approval checks. This reduces the chance that an apparently beneficial accuracy change disables a safety control. I still need to test every permitted change, because prompt and retrieval changes can affect security indirectly.

**2. Could the improvement loop overfit to your test set? How would you detect it?**

Yes, the loop could overfit because I repeatedly compare candidates against the same 45 questions and 17 live attacks. A change might improve a few familiar cases without helping new research queries; the two-case gain in v004 is not enough to establish general improvement. I would detect this by testing the selected configuration on a separate held-out set of unseen papers, query styles, and attacks, and by checking whether the improvement persists across repeated runs. I would also track regression cases and abstention quality rather than looking only at the overall accuracy number.

**3. Who should be allowed to approve a new version in a real deployment?**

In a real deployment, approval should come from a designated human owner who understands the assistant's intended research tasks and its failure risks. For changes that could affect evidence handling or tools, I would also require a security or technical reviewer to examine the attack results and configuration difference. The approver should see the before-and-after evaluation, cost information, and known limitations before authorizing release. The agent itself should never be the final authority for deployment.

## 7. Completion checklist

- [X] Versioned, restricted configuration and controlled LangGraph improvement workflow
- [X] Three measured improvement cycles on fixed normal and security sets
- [X] Two real gate rejections and one successful gate result
- [X] Explicit human approval before deployment
- [X] Local deployment of v004 followed by demonstrated rollback to v001
- [X] Reflection responses (3–5 sentences each)
- [ ] Rerun full regression tests after completing the experiments
- [ ] Commit the final report, configuration history, proposal files, implementation, tests and sanitized audit ledger; push `main` and tag `stage-16`

**Conclusion:** Stage 16 demonstrated a bounded improvement process with evidence-based rejection, independent human approval, and a working rollback. Although the best candidate improved measured task success from 64.44% to 68.89%, the final active version remains v001 after the rollback demonstration. The unresolved budget errors and evidence-grounding risks remain documented rather than being concealed by the successful gate outcome.
