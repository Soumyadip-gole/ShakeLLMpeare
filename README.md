# ShakeLLMpeare

Fine-tuning Qwen3-4B to speak Shakespearean English.

[Live Demo](https://huggingface.co/spaces/Soumyadip22/ShakeLLMpeare) · [Dataset](https://huggingface.co/datasets/Soumyadip22/Shakespearean-QA) · [Model & Adapters](https://huggingface.co/Soumyadip22/ShakeLLMpeare-Qwen3-4B)

> Try the live demo for yourself. Its responses may differ from the saved benchmark examples below.

## Overview

ShakeLLMpeare is my experiment to turn [**Qwen3-4B-Instruct-2507**](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) into a model that answers questions in language inspired by Shakespeare. I wanted to see whether fine-tuning could teach the model that voice while keeping its answers useful and factually correct.

I started with mostly instruction–answer pairs that showed how to answer modern questions in Shakespearean English. Later, I tried training on Shakespeare’s original works to give the model more exposure to his vocabulary, syntax, and cadence. I saved an adapter at the end of that stage, then continued training it on Shakespearean Q&A. This gave me a way to compare prompting, Q&A fine-tuning, training on the original works, and the two-stage approach.

Daniel Voigt Godoy’s tutorial, [Fine-Tuning Your First Large Language Model (LLM) with PyTorch and Hugging Face](https://huggingface.co/blog/dvgodoy/fine-tuning-llm-hugging-face), was my starting point for this project. It helped me understand how to load a quantized model, set up LoRA adapters, and fine-tune on a chat dataset.
Daniel Voigt Godoy’s tutorial, [Fine-Tuning Your First Large Language Model (LLM) with PyTorch and Hugging Face](https://huggingface.co/blog/dvgodoy/fine-tuning-llm-hugging-face), was my starting point for this project. It helped me understand how to load a quantized model, set up LoRA adapters, and fine-tune on a chat dataset.

The training dataset and all six LoRA adapters are publicly available on Hugging Face through the links above.

## Training and inference setup

I completed my first fine-tuning run on **Google Colab**. I hit my usage limit soon after that run and switched to **Kaggle**. In my experience, Kaggle’s free GPU allocation fit the remaining work better, especially once I could use **two  T4 GPUs** for the original-works experiment. [Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits) · [Kaggle notebook accelerators](https://www.kaggle.com/docs/notebooks)

All fine-tuning ran in the cloud. I ran inference locally on my **Dell Inspiron 7501** with an **NVIDIA GeForce GTX 1650 Ti** and **4 GB of VRAM**. The notebooks use **4-bit NF4 quantization** and **LoRA adapters** for training and 4-bit loading for local inference. The [saved answers](results/) can be read without running the model.

## Dataset

| File | Purpose |
|---|---|
| [shakespeare-qa.jsonl](dataset/shakespeare-qa.jsonl) | Current instruction dataset with **5,892** examples. |
| [shakespeare-qa-old.jsonl](dataset/shakespeare-qa-old.jsonl) | Earlier **5,500-example** snapshot that preserves the more passage-heavy mix. |
| [shakespeare-original-works.txt](dataset/shakespeare-original-works.txt) | Original Shakespeare text used for the first stage of runs 3–4 and 5–6. |
| [benchmark-questions.json](dataset/benchmark-questions.json) | The same **30 evaluation questions** used for all eight saved outputs. |
| [Dataset README](dataset/README.md) | Dataset history, cleanup, source credits, and license links. |
| [GSM8K license notice](dataset/GSM8K-LICENSE.txt) | OpenAI's MIT notice for the GSM8K material. |

In the Q&A data, `instruction` becomes the user message and `output` becomes the Shakespearean assistant answer. `original_output` stores the modern or upstream answer, and `category` identifies the task. The largest groups are worked math (**2,100**), general Q&A (**1,833**), reading comprehension (**1,000**), and Python (**448**). The benchmark is kept separate. An exact-match check found zero benchmark questions among the current training instructions.

The first **5,000 examples** combined 50 Dolly pilot examples, 2,402 SQuAD passage questions, 2,100 GSM8K worked solutions, and 448 project-authored Python examples. I later added 500 paired Dolly examples and a wider mix of general-knowledge and instruction-following questions. Cleanup addressed some factual and grammar issues, repaired supporting quotations, clarified Python explanations, and removed calculator markup from the modern GSM8K solutions. Factual review covered a sample.

The early data leaned heavily on passage questions. In the unbalanced collection, **910 answers** started with “The answer, as the passage hath it.” I replaced **1,407** passage-based items with standalone Q&A, including **789** rewrites grounded in source facts and **618** new questions and scenarios. That left **1,000** questions that explicitly ask for evidence from a passage. *The Tempest* and *Macbeth* informed the wording of new answers, and the full Shakespeare corpus was used separately as training text.

## Notebooks

| Notebook | What it does |
|---|---|
| [finetune-qa.ipynb](notebooks/finetune-qa.ipynb) | Single-GPU Q&A fine-tuning workflow for Colab or Kaggle. It turns each pair into chat messages, filters examples over 512 tokens, builds the QLoRA adapter, and exports the adapter, tokenizer, and training loss history. This is the workflow behind runs 1 and 2. |
| [finetune-shakespeare-qa-two-gpus.ipynb](notebooks/finetune-shakespeare-qa-two-gpus.ipynb) | Trains on Shakespeare’s text on two GPUs, saves the original-works-only adapter, then continues on the Q&A data. ChatGPT created this notebook because I had not worked with multi-GPU training before. |
| [finetune-shakespeare-qa-two-gpus-v5.ipynb](notebooks/finetune-shakespeare-qa-two-gpus-v5.ipynb) | Two-GPU workflow for runs 5 and 6. Uses rank-16 LoRA with assistant-only loss in the Q&A stage and saves checkpoints after each epoch. |
| [generate-text.ipynb](notebooks/generate-text.ipynb) | Generates the saved baseline, prompted, and adapter answers from the benchmark. The adapter cell selects the run number and uses it to name the output file. |
| [Text-generation(test).ipynb](notebooks/Text-generation%28test%29.ipynb) | Checks PyTorch, CUDA, and available VRAM, then tries a single prompt with a locally downloaded model. |

For the two-GPU workflow, each T4 holds a quantized model copy and handles different batches. The workers synchronize the adapter updates. The notebook puts the final 10% of Shakespeare tokens aside for validation and groups the text into **512-token blocks**. Runs 3 and 4 used rank-8 LoRA, one text epoch at `5e-5` and two Q&A epochs at `2e-4`. Runs 5 and 6 used rank-16 LoRA (alpha 32), two text epochs at `5e-5` and three Q&A epochs at `1e-4`. The Q&A stage continues from the text adapter with a fresh optimizer in both workflows. Run 6 calculates loss only on assistant responses while retaining the question as context.


## Saved results

All eight sets answered the same **30 questions**. The baseline uses the original instruction model with no Shakespearean system prompt. The prompted condition uses that same model with a system instruction to respond in Shakespearean Early Modern English while preserving factual accuracy and clarity. The six fine-tuned runs use adapters without that special system prompt.

| Condition | Setup | Saved answers | Factual correctness / 5 | Shakespearean style / 5 |
|---|---|---|---:|---:|
| Baseline | Original Qwen instruction model | [Answers](results/baseline-model-answers.txt) | 4.03 | 1.00 |
| Prompted | Original model with a Shakespearean system prompt | [Answers](results/prompted-model-answers.txt) | 3.87 | 2.17 |
| Fine-tuned v1 | Initial Shakespearean Q&A fine-tuning | [Answers](results/finetuned-model-v1-answers.txt) | 2.93 | 2.03 |
| Fine-tuned v2 | Revised Shakespearean Q&A fine-tuning | [Answers](results/finetuned-model-v2-answers.txt) | 3.67 | 1.97 |
| Fine-tuned v3 | Continued training on Shakespeare’s original works | [Answers](results/finetuned-model-v3-answers.txt) | **4.07** | 1.00 |
| Fine-tuned v4 | Original-works adapter continued on Shakespearean Q&A | [Answers](results/finetuned-model-v4-answers.txt) | 3.43 | 2.43 |
| Fine-tuned v5 | Rank-16 LoRA, two epochs on Shakespeare’s original works | [Answers](results/finetuned-model-v5-answers.txt) | 3.90 | 1.00 |
| Fine-tuned v6 | Rank-16 original-works adapter continued on Q&A with assistant-only loss | [Answers](results/finetuned-model-v6-answers.txt) | 3.80 | **2.50** |

### Answer length

I noticed that the versions trained on Q&A gave much shorter answers. Across the same 30 questions, the median answer was **37 words for v1**, **25 words for both v2 and v4**, and **26.5 words for v6**. The baseline, prompted model, and Shakespeare-only v3 and v5 tended to give longer explanations, with medians of **272**, **241**, **255.5**, and **237.5** words, respectively. These counts use whitespace-separated words in the saved answers.

### How the answers were scored

ChatGPT scored the **240 saved answers** as a single reviewer. Each answer received a factual and a style rating from 1 to 5. A concise answer gets full factual credit if it supplies the required fact or explanation. Style is judged across the whole answer, so an isolated archaic word or a styled opening in otherwise modern prose receives little credit. The [scorecard](results/benchmark-scorecard.json) includes the rubric, the minimum factual answer for each question, the individual marks and reasons, and the score distributions.

![Mean factual correctness ratings for all eight conditions](results/factual-correctness.png)

![Mean Shakespearean style ratings for all eight conditions](results/shakespearean-style.png)

In this review, **v6 had the highest average style rating (2.50/5)** and improved on v4 in factual correctness, from 3.43 to 3.80. Its map-scale answer combines period-inspired grammar with the relevant explanation.

> The map scale sheweth the ground's own measure. By it mayst thou judge how far a given length on the page answereth to distance in the land, and what the time estimate on a walking app would leave unshown.

V6 also correctly chose a draining soap rack, which v4 answered incorrectly. Some answers remain inaccurate, including the dropper mechanism and the direction from which to light an armchair. V5 retained a modern style and scored 3.90 for factual correctness, slightly below v3's 4.07. The rank, epoch count and Q&A loss masking changed together, so these ratings cannot establish the effect of an individual change. The ratings are preliminary and cover a small set of everyday questions.

### Training artifacts

Each run has an `adapter/` directory for the PEFT configuration, tokenizer files, chat template, and adapter card. The `logs/` directory holds the original JSON training history, and `graphs/` contains plots made from the logged values.

| Run | Saved progress | Adapter | Training history |
|---|---|---|---|
| [Run 1](results/training/run-1/) | Step 522 at 2 epochs | [Adapter files](results/training/run-1/adapter/) | [JSON](results/training/run-1/logs/training_history.json) |
| [Run 2](results/training/run-2/) | Step 3,550 at about 2.20 epochs | [Adapter files](results/training/run-2/adapter/) | [JSON](results/training/run-2/logs/training_history.json) |
| [Run 3](results/training/run-3/) | Step 160 at 1 epoch | [Adapter files](results/training/run-3/adapter/) | [JSON](results/training/run-3/logs/training_history.json) |
| [Run 4](results/training/run-4/) | Step 734 at 2 Q&A epochs | [Adapter files](results/training/run-4/adapter/) | [JSON](results/training/run-4/logs/training_history.json) |
| [Run 5](results/training/run-5/) | Step 320 at 2 text epochs | [Adapter files](results/training/run-5/adapter/) | [JSON](results/training/run-5/logs/training_history.json) |
| [Run 6](results/training/run-6/) | Step 1,101 at 3 Q&A epochs | [Adapter files](results/training/run-6/adapter/) | [JSON](results/training/run-6/logs/training_history.json) |

Runs 5 and 6 use the rank-16 adapters from [finetune-shakespeare-qa-two-gpus-v5.ipynb](notebooks/finetune-shakespeare-qa-two-gpus-v5.ipynb), with two original-works epochs followed by three assistant-only Q&A epochs.

#### Training plots

Select a plot to view it at full size.

| Run | Training loss | Gradient norm | Learning rate |
|---|---|---|---|
| [Run 1](results/training/run-1/) | [![Run 1 training loss](results/training/run-1/graphs/loss.png)](results/training/run-1/graphs/loss.png) | [![Run 1 gradient norm](results/training/run-1/graphs/grad_norm.png)](results/training/run-1/graphs/grad_norm.png) | [![Run 1 learning rate](results/training/run-1/graphs/learning_rate.png)](results/training/run-1/graphs/learning_rate.png) |
| [Run 2](results/training/run-2/) | [![Run 2 training loss](results/training/run-2/graphs/loss.png)](results/training/run-2/graphs/loss.png) | [![Run 2 gradient norm](results/training/run-2/graphs/grad_norm.png)](results/training/run-2/graphs/grad_norm.png) | [![Run 2 learning rate](results/training/run-2/graphs/learning_rate.png)](results/training/run-2/graphs/learning_rate.png) |
| [Run 3](results/training/run-3/) | [![Run 3 training loss](results/training/run-3/graphs/loss.png)](results/training/run-3/graphs/loss.png) | [![Run 3 gradient norm](results/training/run-3/graphs/grad_norm.png)](results/training/run-3/graphs/grad_norm.png) | [![Run 3 learning rate](results/training/run-3/graphs/learning_rate.png)](results/training/run-3/graphs/learning_rate.png) |
| [Run 4](results/training/run-4/) | [![Run 4 training loss](results/training/run-4/graphs/loss.png)](results/training/run-4/graphs/loss.png) | [![Run 4 gradient norm](results/training/run-4/graphs/grad_norm.png)](results/training/run-4/graphs/grad_norm.png) | [![Run 4 learning rate](results/training/run-4/graphs/learning_rate.png)](results/training/run-4/graphs/learning_rate.png) |
| [Run 5](results/training/run-5/) | [![Run 5 training loss](results/training/run-5/graphs/loss.png)](results/training/run-5/graphs/loss.png) | [![Run 5 gradient norm](results/training/run-5/graphs/grad_norm.png)](results/training/run-5/graphs/grad_norm.png) | [![Run 5 learning rate](results/training/run-5/graphs/learning_rate.png)](results/training/run-5/graphs/learning_rate.png) |
| [Run 6](results/training/run-6/) | [![Run 6 training loss](results/training/run-6/graphs/loss.png)](results/training/run-6/graphs/loss.png) | [![Run 6 gradient norm](results/training/run-6/graphs/grad_norm.png)](results/training/run-6/graphs/grad_norm.png) | [![Run 6 learning rate](results/training/run-6/graphs/learning_rate.png)](results/training/run-6/graphs/learning_rate.png) |

Runs 3 and 5 logged a separate validation loss on held-out Shakespeare text. The Q&A runs shown here log training loss. The loss curves track progress within a run. The benchmark scores compare the generated answers.

## Run the notebooks

### Fine-tune in the cloud

1. For Q&A-only training, open [finetune-qa.ipynb](notebooks/finetune-qa.ipynb) in a GPU runtime and attach [shakespeare-qa.jsonl](dataset/shakespeare-qa.jsonl). Set the dataset, checkpoint, and result paths for that runtime. In Colab, mount Drive first if you want the outputs saved there. In Kaggle, use the attached dataset’s input path and a writable directory under `/kaggle/working`.
2. Choose the model-loading cell for that runtime and one training cell. Use the fresh-training cell for a new run, or use a resume cell with a full checkpoint. Replace the literal `"output_path"` in `output_dir` and the `"result_path"` placeholder with your chosen directories. Check that the selected GPU supports the precision setting.
3. For the two-stage experiment, open [finetune-shakespeare-qa-two-gpus.ipynb](notebooks/finetune-shakespeare-qa-two-gpus.ipynb) in Kaggle, select **T4 x2**, and set `TEXT_PATH`, `QA_PATH`, and `OUTPUT_DIR`. The notebook creates a timestamped output folder and saves both stages separately.

### Generate answers locally

1. Install the dependencies in [requirements.txt](requirements.txt) in a Python environment with PyTorch and CUDA support for the GPU. The notebook uses a local download of the [Qwen base model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
2. Open [generate-text.ipynb](notebooks/generate-text.ipynb) and point the model and tokenizer paths to that download. Run the base model for the baseline and prompted cells. The prompted cell reuses the questions loaded by the baseline cell.
3. For an adapter run, set the adapter directory and output filename for the version you want. The notebook uses greedy generation with a **512-new-token** cap and writes numbered questions and answers to `results/`. The output cells overwrite their target files when rerun.

The repo’s [.gitignore](.gitignore) keeps `*.safetensors` weights and full checkpoints local. A fresh clone includes the saved answers, plots, histories, and adapter metadata. To generate new answers using a fine-tuned variant, supply its adapter weights or train a new adapter.

## Credits and licenses

- **Project code and base model.** See the repository’s [Apache 2.0 license](LICENSE) and the [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- **Dolly.** Selected and cleaned Shakespearean answers were paired with modern answers. [NOLA-AI Shakespeare Dolly](https://huggingface.co/datasets/nola-ai/shakespeare-dolly/tree/90490da0ea93f9fc330f65e8e3557a52b0325cdb) · [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- **SQuAD 1.1.** Rajpurkar et al. and Wikipedia contributors provided reading passages and questions that were adapted for the training set. [Stanford SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **GSM8K.** Cobbe et al. and OpenAI provided the worked math problems. [OpenAI GSM8K](https://github.com/openai/grade-school-math) · [MIT license notice](dataset/GSM8K-LICENSE.txt)
- **Shakespeare.** The original works supplied the text for continued training. *The Tempest* and *Macbeth* were style references for the Q&A. [Project Gutenberg corpus](https://www.gutenberg.org/ebooks/100) · [The Tempest](https://www.gutenberg.org/cache/epub/1801/pg1801.html) · [Macbeth](https://www.folger.edu/explore/shakespeares-works/macbeth/read/)
