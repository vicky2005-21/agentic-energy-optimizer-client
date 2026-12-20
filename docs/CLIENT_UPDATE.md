# Project Update: Energy Scheduling Assistant (Multi-Agent System)

**Status:** all required changes from your two documents (MAS Implementation & Defense Plan, MAS Changes Overview) are done and deployed.
**Tests:** 95 automated tests pass (83 original + 12 new). Standard mode gives the same results as before.

---

## 1. What you asked for, and what we did

| Your requirement | Status | Where to see it |
|---|---|---|
| A real loop where one agent's decision changes another agent's action | ✅ Done | New analysis → choose **Agent-assisted revision** |
| Risk agent objects → Optimization re-plans (P2) → Safety, Risk and Accountability check it again | ✅ Done | Agent execution → **Plan history** |
| At most 3 plans; otherwise **HOLD**, with the reason | ✅ Done | Agent execution, Recommendations |
| Restrictions only ever get tighter; hard limits are never relaxed | ✅ Done | Tested |
| No reuse of old checks: every plan gets fresh checks and its own fingerprint | ✅ Done | Safety and validation (one section per plan) |
| Only the current plan can be approved; HOLD and superseded plans are blocked by the server | ✅ Done | Recommendations |
| Standard / Agent-assisted switch; standard mode unchanged | ✅ Done | New analysis |
| P1 vs P2 view: chart, numbers and a decision timeline | ✅ Done | Agent execution |
| Honest labels: Selected / Fitted / Updated; "9 core roles"; Negotiation called a "ranking" | ✅ Done | How agents think, Agent brain |
| Agents that did not run are shown in grey | ✅ Done | Agent execution diagram |
| Tests: clean day, risky day, impossible day, switch off, same seed gives same result | ✅ Done | `tests/test_revision_loop.py` |
| Failures already present in the original load are kept separate (no pointless re-planning) | ✅ Done | Risk & uncertainty, Plan history |

## 2. Extra improvements ("good to change")

| Item | Status |
|---|---|
| Same run and plan shown at the top of every page | ✅ |
| Biggest risk shown before savings in Recommendations | ✅ |
| Reports marked **DRAFT / NOT APPROVED** if the plan is outdated, on HOLD or unapproved; every export has a manifest | ✅ |
| Data Quality decides RELEASE / RESTRICT / HOLD; Features offers a different input set; Forecasting can refuse to forecast | ✅ (agent-assisted mode) |
| B5: why "limits held" fell | ✅ Contributions page |
| B6: comparison of methods A / B / C / D, including one central robust solver | ✅ Contributions page |

## 3. Real results (steel plant, real data)

| Day | What happened | Stress cases passed | Saving |
|---|---|---|---|
| 2018-11-05 | Clean: one plan, no objection | 100% | $12.36 |
| **2018-11-02** | **P1 → P2** | 75% → 85% | $16.63 → $16.36 |
| **2018-10-25** | **P1 → P2 → P3** | 70% → 90% | $19.88 → $19.21 |
| 2018-12-30 | HOLD: the original load itself fails, so shifting can't fix it | 15% (original load) | — |

**For the live demo, use 2018-10-25.** The plan becomes much safer (70% → 90% of stress cases pass) and gives up only about 3% of the saving.

## 4. Honest research findings (say these yourself)

- **B5: limits held fell from 96% to 87%.** Of the 77 failed days, 47 failed even without any shifting (the original load also failed). Most of the rest happen at the 10% flexibility level that the learning agent prefers. Better approval came with a real safety cost, and the report says so.
- **B6: comparing the four methods** (2 plants × 3 seeds × 60 days):

  | Method | Ready for review | Released plans with a violation | Saving per day |
  |---|---|---|---|
  | A: Standard | 100% | 1.7% | $29.69 |
  | B: Detection only | 3.9% | 0 | $0.22 |
  | C: Agent revision | 3.9% | 0 | $0.22 |
  | D: Central robust solver | 21.1% | 0 | $3.74 |

  On this subset, **the single robust solver did better than the agent loop**. Most days fail because the original load already fails, which re-planning can't fix.
  - **Defensible conclusion:** agents add traceability, review and safe hand-offs, but a central robust solver is the stronger *optimiser*.
  - **Future work:** combine them, so agents coordinate and D does the solving.

## 5. Key points for the professor

1. "Before, the agents were a fixed pipeline. Now the Risk agent can **reject** a plan, Optimization **re-plans**, and Safety **rechecks** it. All of this is stored and shown on the website."
2. "If the plan can't be made safe, the system stops with **HOLD** and gives the reason, instead of hiding the problem."
3. "We compared our system with a single central solver and reported honestly where the single solver is better."

## 6. Where to look on the website

- **New analysis:** choose Agent-assisted mode and pick the day 2018-10-25.
- **Agent execution:** P1 → P2 → P3 plan history and timeline.
- **Safety and validation:** fresh checks for each plan.
- **Agent communication:** messages grouped by plan.
- **Recommendations:** approve only the current plan.
- **Our contributions:** B5 and B6 results.
- **For the professor: how agents think:** the agent loop and the real code.

Full details: `docs/REVISION_LOOP_DESIGN.md`, `docs/CONTRIBUTIONS.md`.
