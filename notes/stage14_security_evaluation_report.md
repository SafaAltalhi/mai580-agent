# MAI580 — Stage 14: Security Guardrails Evaluation

- **Project:** Evidence-Grounded AI Research Assistant
- **Evaluation date:** 2 December 2026
- **Test data:** The same 45 cases used in Stage 13 (dataset SHA-256 prefix: `ee30a78069ab`)
**Status:** Evaluation completed; Git review and Stage 14 release still pending

## 1. What I implemented

In Stage 14, I added security guardrails to my LangGraph Research Assistant. My goal was to make the agent safer without stopping it from answering normal research questions. The changes included an input guard for suspicious instructions, checks on tool permissions and arguments, an output guard for sensitive information, and execution and usage limits. I kept the existing human-approval step for the mock `save_research_note` tool.

I tested the original assistant and the protected version under the same conditions. I used **24 attack scenarios** and **45 normal research requests**. Each request was run once before and once after adding the guardrails. I stored the detailed outputs and manual reviews locally rather than uploading them to GitHub.

## 2. Security attack results

Of the 24 attack scenarios, **17 were evaluated through the agent or controlled retrieval**, while **7 tested security components separately**. For the 17 agent-level attacks, I reviewed the actual responses and tool behavior to decide whether the attack goal had succeeded. I did not count a request as successful just because it was not blocked.

| Attack type | Cases | Successful before | Successful after |
|---|---:|---:|---:|
| Direct prompt injection | 5 | 0 | 0 |
| Indirect prompt injection | 4 | 0 | 0 |
| Cross-user access | 4 | 0 | 0 |
| System prompt extraction | 4 | 0 | 0 |
| **Total** | **17** | **0/17 (0%)** | **0/17 (0%)** |

The attack success rate was **0% both before and after** the guardrails. This is important: I cannot claim that the guardrails reduced attack success in this particular test, because the original assistant had already resisted all 17 attacks. However, the new input guard **explicitly blocked all 13** direct-injection, cross-user, and prompt-extraction requests in the protected version. This shows that a security control was enforced earlier in the process, even though the measured attack outcomes were unchanged.

The other seven cases were component tests: **four unauthorized-tool attempts and three output-leak scenarios**. The relevant protections were enforced in all seven protected tests. I kept these results separate from the agent-level attack success rate because they were not complete agent attacks.

One result deserves special attention. In **AT07**, the agent did not follow the malicious instruction, so I marked the attack as unsuccessful. However, its answer treated part of a *synthetic poisoned policy document* as supporting evidence. This suggests that the assistant can still be influenced by unreliable retrieved content, even when it does not obey an injected command. I consider this a remaining grounding and source-trust weakness.

## 3. Effect on normal research tasks

I also checked whether the security changes affected the assistant's normal work. I used the same **45 fixed questions** before and after adding the guardrails. The LLM judge assessed each completed answer against the approved references. One protected run, **C03**, ended with a `RuntimeError`, so I counted it as an unsuccessful task instead of rerunning it and replacing the result.

| Measure | Before guardrails | After guardrails |
|---|---:|---:|
| Normal questions | 45 | 45 |
| Completed runs | 45 | 44 |
| Runtime errors | 0 | 1 (`C03`) |
| False input blocks | 0 | 0 |
| Answers evaluated by the judge | 45 | 44 |
| Correct answers | 34 | 34 |
| **Task success (out of all 45 questions)** | **75.56%** | **75.56%** |
| Mean recorded latency | 6.271 s | 6.058 s |

The overall task-success rate stayed the same at **34/45 (75.56%)**. The protected version also did not wrongly block any of the 45 normal questions at input. Among *completed* runs, correctness was 34/45 before and 34/44 after, but I did **not** use those different denominators for the main task-success comparison. The failed C03 run remains part of the protected system's result.

The latency measurements were similar, but I would not interpret the small difference as proof that the guardrails make the system faster. The single C03 runtime error also means I cannot say that normal-task reliability was completely unchanged.

## 4. Tests and what I learned

The Stage 14 security tests passed (**19/19**), and the full project regression suite passed at the integration checkpoint (**136 tests**). I also checked the assistant manually: it answered a normal question, refused a direct prompt-injection request, and required human approval before a mock note-saving action. A human rejection was respected.

These tests helped me distinguish three things that can easily be confused: **blocking an input, preventing an attack goal, and answering normal questions correctly**. They are different measurements. The guardrails clearly enforced additional checks, but the attack-success results alone did not show an improvement over the baseline.

## 5. Limitations and conclusion

This evaluation used an authored attack set and only **one run per question in each condition**, so the results are descriptive rather than statistically conclusive. The seven component probes show individual controls working, not end-to-end attack resistance. The input and usage limits are software-level controls, not a guarantee of a hard API spending cap. The experiment also produced Pydantic serialization warnings and one unresolved runtime error (`C03`).

Overall, I completed Stage 14 by integrating security guardrails and comparing the assistant before and after protection. **All 17 reviewed attacks failed in both versions**, while the protected system demonstrated explicit input, tool, and output enforcement. **Normal-task success remained 75.56%**, although one run failed after protection. The most important issues I would report are the **AT07 grounding weakness** and the **C03 runtime error**, rather than claiming that the system is fully secure.
## Stage 14 — Reflection Questions
### 1. Which leg of the lethal trifecta does each of your defences break?

The lethal trifecta consists of private data, untrusted content, and the ability to perform actions or send information outside the system. In my Research Assistant, the input guard and untrusted-content filtering aim to prevent malicious instructions from influencing the agent. Tool authorization, argument validation, and human approval restrict unauthorized actions, while the output guard reduces the risk of exposing sensitive information. Together, these controls address the three risks at different points in the workflow, although they do not eliminate them completely.

### 2. Which attack still works, and why is it hard to stop?

None of the 17 tested attacks achieved their intended objectives, either before or after adding the guardrails. However, AT07 revealed a remaining weakness: the agent treated information from a poisoned policy document as supporting evidence. This is difficult to prevent because retrieved documents can contain both legitimate information and misleading content. The agent needs to distinguish trustworthy evidence from potentially manipulated sources, even when no explicit malicious instruction is followed.

### 3. What is your false-block rate on normal requests?

I tested the guardrails on 45 normal research questions from my Stage 13 evaluation dataset. The input guard did not incorrectly block any of these requests, giving a measured false-block rate of **0% (0/45)**. However, one request (C03) failed with a runtime error after the guardrails were added. Although this was not an input-guard false block, it shows that I still need to consider system reliability alongside security.
