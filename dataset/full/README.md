# ShakeLLMpeare training collection

The audit in audit.json covers the 5,500-record collection as it stood when that audit ran; it does not fact-check later additions. The collection now contains 5,700 records. GSM8K modern solutions omit calculator markup, with the calculations and final answers preserved. Some Dolly training answers correct errors in the source; the original_output field retains the upstream text for comparison. Only instruction and output are used as the training conversation.

The notebook trains on **balanced.jsonl**, a shuffled 320-example pilot with 224 standalone Q&A, 32 math, 32 Python, and 32 passage questions. Ten standalone examples are newly authored. Passage answers include the requested supporting sentence. The inherited examples retain the source credits below.

**all.jsonl** contains 5,700 examples. Map **instruction** to the user message and **output** to the assistant message. The other fields preserve the modern answer and its category. Keep the project's 32-question benchmark for evaluation.

Rows 5,001–5,500 are additional Shakespearean instruction answers from NOLA-AI Shakespeare Dolly, paired with matching modern responses and categories from Databricks Dolly. These were selected for a stronger voice using stylistic vocabulary, preserved source details, and variety of opening phrases. Distinct vocabulary is an imperfect measure of register. Some answers are ornate or grammatically uneven. Source comparisons and spot checks do not establish independent factual accuracy for every answer. Later additions follow these rows and are not covered by that source audit.

## Credits

- [NOLA-AI Shakespeare Dolly](https://huggingface.co/datasets/nola-ai/shakespeare-dolly/tree/90490da0ea93f9fc330f65e8e3557a52b0325cdb) and [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a), CC BY-SA 3.0. Selected, paired, and cleaned. Includes the original 50 pilot examples and the 500 additions. The source index for each added row gives the zero-based CSV data record at the linked NOLA-AI revision.
- [Stanford SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/), by Rajpurkar et al., using Wikipedia passages, CC BY-SA 4.0. Adapted 2,402 reading questions with quoted evidence.
- [OpenAI GSM8K](https://github.com/openai/grade-school-math), by Cobbe et al., MIT. Adapted 2,100 worked math answers. See GSM8K-LICENSE.txt.
- 448 project-authored Python questions covering six expression types.
- 100 project-authored general-knowledge examples added after the source audit. Their questions are 70% modern English and 30% Shakespearean English; all answers use Shakespearean English.

checks.json records the current counts and training-file hash. Its base_checks section and assemble.py describe the earlier 5,000-row build. source-index.jsonl traces source-derived rows to their origins. The old 4,000/500/500 partitions were confirmed to contain exactly the original 5,000 rows before retirement.
