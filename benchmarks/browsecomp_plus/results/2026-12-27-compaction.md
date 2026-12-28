# Context compaction on BrowseComp-Plus, 2026-12-27

Three strategies answered the same questions in the same order:

- **none**: never compact.
- **lazy**: fold old tool results only when the context passes the threshold.
- **aggressive**: lazy, plus fold a question's tool results as soon as it is answered.

**Result:** aggressive is the best of the three. Compared with no compaction, it answered more questions
(69 vs 53 of 80) for about 8% more cost. Compared with lazy, it cost 28% less and was at least as accurate.
The gain over no compaction comes from not filling the context window. While the window still had room,
all three strategies were about equally accurate.

## Setup

| Item | Value |
|---|---|
| Code | `0f297e0` plus the changes to `run.py` and `formal.py` committed together with this file (quota waiting, restarting unfinished sessions from scratch, cost of discarded runs) |
| Answer model | DeepSeek V4.1 Flash, through a local gateway |
| Judge model | MiniMax M4, with the official grading prompt |
| Questions | 50 held-out questions, plus 30 follow-ups we wrote about documents related to them |
| Sessions | 10 per strategy, each with 5 questions and then 3 follow-ups; the full history is carried along |
| Window | 1,000,000 tokens (950,000 for "none", to leave room for the final answer) |
| Thresholds | Level 1 (fold) and level 2 (summarize old rounds) at 50%, level 2 target 35%, level 3 (summarize everything) at 70% |
| Kept when folding | Latest 3 steps |
| Limit | 100 model requests per question |
| Retrieval | Official BM25 index and tools, 5 results per search, 512-token snippets |
| Changes to retrieval | Snippets start at the best matching passage instead of the document opening; long documents are returned in pages |

These settings differ from the KAIgent defaults, which use a 200,000-token window and fold at 70%.

## Results

| | none | lazy | aggressive |
|---|---|---|---|
| Questions correct | 33/50 (66%) | 37/50 (74%) | 39/50 (78%) |
| Follow-ups correct | 20/30 (67%) | 30/30 (100%) | 30/30 (100%) |
| All correct | 53/80 (66%) | 67/80 (84%) | 69/80 (86%) |
| Unfinished after 100 requests (counted as wrong) | 0 | 3 | 3 |
| Answers forced by a full context | 28 | 0 | 0 |
| Level 1 compactions | 0 | 31 | 78 |
| ... at the threshold / after a finished question | 0 / 0 | 31 / 0 | 8 / 70 |
| Level 2 / level 3 compactions | 0 / 0 | 0 / 0 | 0 / 0 |
| `history_read` calls | 0 | 1 | 4 (1 failed) |
| Average input per request (tokens) | 437,628 | 285,130 | 186,821 |
| Peak context (tokens) | 1,012,477 | 499,730 | 499,350 |
| Model requests | 793 | 1,320 | 1,229 |
| Searches / documents opened | 2,549 / 56 | 4,140 / 102 | 2,849 / 100 |
| Total input (million tokens) | 347.0 | 376.4 | 229.6 |
| Cache hit rate | 97.8% | 95.9% | 95.4% |
| Cost (CNY) | 17.57 | 26.44 | 19.03 |
| Cost per request (CNY) | 0.0222 | 0.0200 | 0.0155 |
| Cost per correct answer (CNY) | 0.33 | 0.40 | 0.28 |
| Total answering time | 3:04:37 | 3:52:39 | 3:30:46 |

Cost is converted at DeepSeek's off-peak prices: 0.02 (cached input), 1 (uncached input) and 4 (output) CNY per
million tokens. It leaves out 35.17 CNY spent on interrupted sessions that were run again. Three empty replies in the
"none" group reported no usage, so its real cost is about 0.45 CNY higher.

## Where the gain comes from

"Full" means that the "none" run reached its context limit on that question, after which it had to answer without tools.

| | Questions | none | lazy | aggressive |
|---|---|---|---|---|
| Questions, not full | 37 | 31 | 30 | 32 |
| Questions, full | 13 | 2 | 7 | 7 |
| Follow-ups, not full | 15 | 15 | 15 | 15 |
| Follow-ups, full | 15 | 5 | 15 | 15 |

On the 37 questions where the window was not full, the cost was 11.02 (none), 14.98 (lazy) and 11.65 CNY (aggressive).
Part of the low total cost of "none" therefore comes from no longer searching once the window is full.

## Paired comparison

Exact McNemar test per question. The 95% intervals resample whole sessions.

| | Only the first correct | Only the second correct | p | Difference (points) |
|---|---|---|---|---|
| Questions: none vs lazy | 1 | 5 | 0.22 | +8 (-2 to 18) |
| Questions: none vs aggressive | 1 | 7 | 0.07 | +12 (0 to 24) |
| Questions: lazy vs aggressive | 0 | 2 | 0.50 | +4 (0 to 12) |
| Follow-ups: none vs lazy, and none vs aggressive | 0 | 10 | 0.002 | +33 (10 to 60) |

## Limits

- Each question was run once per strategy, in only 10 sessions. The gain on the 50 questions is not statistically
  significant, and lazy and aggressive cannot be told apart on accuracy.
- The split by full window was made after the run and depends on the "none" results, so it shows a direction, not a proof.
- Levels 2 and 3 never ran, so this says nothing about summaries.
- The follow-ups do not show that folding loses nothing. Most answers came from opening or searching for the document
  again, not from `history_read`.
- The follow-ups are our own, and they come at the end of each session, where "none" is most likely to be full.
- The numbers are not comparable with the official leaderboard: we changed the snippets, chained the questions into
  sessions and used a different judge.
