# ShakeLLMpeare training collection

[shakespeare-qa.jsonl](shakespeare-qa.jsonl) contains **5,892 instruction–answer pairs** for training a model to answer modern questions in Shakespearean English. Training uses `instruction` as the user message and `output` as the assistant answer. `original_output` holds the modern or upstream answer, and `category` identifies the task. The 30 questions in [benchmark-questions.json](benchmark-questions.json) are reserved for evaluation.

## How the dataset evolved

- **Initial build.** The first 5,000 rows combined 50 Dolly pilot examples, 2,402 SQuAD reading-comprehension examples, 2,100 worked GSM8K solutions, and 448 project-authored Python questions. Later additions included 500 paired Dolly examples and a broader set of general-knowledge and instruction-following tasks.
- **Cleanup.** Source checks and targeted edits corrected some Dolly answers and verb forms, restored supporting quotations, and clarified Python explanations. GSM8K solutions had calculator markup removed while retaining the calculations and final answers. Factual review covered a sample.
- **Rebalance.** Passage questions were overrepresented, and 910 answers opened with “The answer, as the passage hath it.” The rebalance replaced 1,407 passage questions with standalone Q&A, including 789 rewrites grounded in source facts and 618 new questions and scenarios. That left 1,000 passage questions that explicitly ask for evidence, while keeping the total at 5,892.

The Shakespeare-only training stage used [shakespeare-original-works.txt](shakespeare-original-works.txt). The combined run trained on that text first and then on the Q&A pairs.

## Credits

- **Dolly.** Selected and cleaned Shakespearean answers paired with modern answers. [NOLA-AI Shakespeare Dolly](https://huggingface.co/datasets/nola-ai/shakespeare-dolly/tree/90490da0ea93f9fc330f65e8e3557a52b0325cdb) · [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- **SQuAD 1.1.** Rajpurkar et al. and Wikipedia contributors provided passages and questions adapted for reading comprehension and standalone Q&A. [Stanford SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **GSM8K.** Cobbe et al. and OpenAI provided the worked math problems. [OpenAI GSM8K](https://github.com/openai/grade-school-math) · [MIT license notice](GSM8K-LICENSE.txt)
- **Shakespeare.** The original works supplied the training corpus. *The Tempest* and *Macbeth* informed the word order, cadence, and verb forms of new answers. [Project Gutenberg corpus](https://www.gutenberg.org/ebooks/100) · [The Tempest](https://www.gutenberg.org/cache/epub/1801/pg1801.html) · [Macbeth](https://www.folger.edu/explore/shakespeares-works/macbeth/read/)
