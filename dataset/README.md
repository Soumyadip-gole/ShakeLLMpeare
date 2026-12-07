# ShakeLLMpeare training collection

`all.jsonl` contains 5,892 examples. The training notebook reads `all.jsonl` and maps `instruction` to the user message and `output` to the assistant message. `original_output` preserves a modern answer or the original short answer from the source, and `category` identifies the task. Keep `questions.json` separate for evaluation.

The current collection has 1,000 reading-comprehension examples. Each contains a passage and explicitly requests evidence from it. The rebalance replaced 1,407 passage examples with standalone `general_qa` examples. It removed all 910 passage answers that opened with “The answer, as the passage hath it” and prioritized the other recurring evidence frames when selecting replacements. The total row count stayed fixed.

Of the replacements, 789 recast source facts as standalone questions and direct answers. The remaining 618 are independently written questions and scenario variants. The new writing draws on Shakespeare’s clause order, cadence, and verb forms, using *The Tempest* and *Macbeth* as style references. Standalone answers state the fact or explain the reasoning without citing a passage.

`audit.json` describes the historical 5,500-record snapshot before the rebalance and later additions. Its line references and findings apply to that snapshot. The new records were screened for schema, repeated passage framing, and overlap with the benchmark. Factual review covered a sample. GSM8K modern solutions omit calculator markup and preserve the calculations and final answers.

## Credits

- [NOLA-AI Shakespeare Dolly](https://huggingface.co/datasets/nola-ai/shakespeare-dolly/tree/90490da0ea93f9fc330f65e8e3557a52b0325cdb) and [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a), CC BY-SA 3.0. Selected, paired, and cleaned. Includes the original 50 pilot examples and the 500 additions. The source index for each added row gives the zero-based CSV data record at the linked NOLA-AI revision.
- [Stanford SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/), by Rajpurkar et al., using Wikipedia passages, CC BY-SA 4.0. Source for the retained reading questions and the standalone rewrites identified in `source-index.jsonl`.
- [OpenAI GSM8K](https://github.com/openai/grade-school-math), by Cobbe et al., MIT. Adapted 2,100 worked math answers. See GSM8K-LICENSE.txt.
- 448 project-authored Python questions covering six expression types.
- Project-authored general-knowledge and standalone scenario questions.
- Shakespeare style references. [The Tempest](https://www.gutenberg.org/cache/epub/1801/pg1801.html) and [Macbeth](https://www.folger.edu/explore/shakespeares-works/macbeth/read/).

`checks.json` records current counts, the rebalance, and the training-file hash. Its `base_checks` section and `assemble.py` describe the earlier 5,000-row build. In `source-index.jsonl`, a `SQuAD-derived standalone Q&A` entry preserves the original SQuAD question ID, and `standalone-qa-rebalance` identifies new project-authored material.
