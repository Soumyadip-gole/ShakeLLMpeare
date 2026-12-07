# ShakeLLMpeare

## LLM fine-tuning, evaluation, and benchmarking project

**Project description:** Fine-tuning and benchmarking modern
instruction-following language models to answer contemporary questions
in Early Modern English (Shakespearean English), while measuring the
effect on factual accuracy, instruction-following, and inference
performance.

------------------------------------------------------------------------

## 1. Problem statement and research question

**Research question**

> Can parameter-efficient fine-tuning teach modern instruction-following
> LLMs to answer arbitrary questions in Shakespearean English without
> significantly degrading factual accuracy, reasoning, clarity, or
> instruction-following?

The project is more than a Shakespeare-style chatbot. It is an
end-to-end experiment in model selection, dataset preparation,
supervised fine-tuning, inference, evaluation, and performance
benchmarking.

## 2. Overall workflow

1.  Select candidate instruction-tuned models.
2.  Set up a reproducible local inference environment.
3.  Run baseline inference on a fixed evaluation benchmark.
4.  Run a prompted baseline using a Shakespearean system instruction.
5.  Prepare and validate a Shakespearean question-answer dataset.
6.  Fine-tune selected models using QLoRA / LoRA.
7.  Run inference with the fine-tuned adapters.
8.  Evaluate quality and benchmark performance.
9.  Build an optional interactive demo.
10. Document results and publish a reproducible repository.

## 3. Model candidates

  Model                             Approx. parameters Role
  ------------------------------- -------------------- ------------------------------------
  Qwen3-4B-Instruct-2507                            4B Primary candidate
  HuggingFaceTB/SmolLM3-3B                          3B Alternative model family
  microsoft/Phi-4-mini-instruct                   3.8B Alternative model family
  google/gemma-3-4b-it                              4B Alternative model family
  Qwen3-1.7B                                      1.7B Smaller model / scaling comparison

Start with Qwen3-4B as the primary model and one smaller alternative. Do
not fine-tune every candidate immediately. First establish that the
inference and evaluation pipeline works.

**Hardware constraint:** The local NVIDIA GTX 1650 Ti has 4 GB VRAM.
Full-precision 3B--4B inference is unlikely to fit entirely in VRAM.
Test quantized inference, CPU offloading, or CPU inference; record the
actual configuration used. Colab will be used for training where
suitable GPU resources are available.

## 4. Phase 1 --- Environment and model setup

**Objective:** Establish a repeatable environment and verify that
candidate models can generate responses.

Tasks: - \[ \] Finish downloading the original Hugging Face model files
(Safetensors, tokenizer, and configuration). - \[ \] Create a Python
3.12 virtual environment. - \[ \] Install compatible versions of
PyTorch, Transformers, Accelerate, PEFT, TRL, Datasets, and supporting
libraries as needed. - \[ \] Record package versions and hardware
details. - \[ \] Load Qwen3 locally using Transformers. - \[ \] Generate
a simple response and save it. - \[ \] Test a smaller model if the
primary model is too demanding.

**Deliverable:** Working inference environment and documented setup
instructions.

## 5. Phase 2 --- Baseline inference and benchmark

**Objective:** Measure how the original model behaves before
fine-tuning.

Use three experiment conditions throughout the project:

  -----------------------------------------------------------------------
  Condition                           Model and instructions
  ----------------------------------- -----------------------------------
  A --- Vanilla                       Original instruction model, no
                                      Shakespearean style instruction

  B --- Prompted                      Same original model, with a
                                      Shakespearean system prompt

  C --- Fine-tuned                    Original model plus trained LoRA
                                      adapter, without a special
                                      Shakespearean system prompt
  -----------------------------------------------------------------------

Initially implement A and B. C will be added after training.

### Evaluation question set

Start with a fixed benchmark of 32 questions, with four questions in
each category:

**A. General knowledge** 1. Why is the sky blue? 2. Explain the
difference between a comet and an asteroid. 3. Why do we have leap
years? 4. How does a refrigerator keep food cold?

**B. Technical explanations** 5. Explain what an API is to someone with
no programming experience. 6. What is the difference between a process
and a thread? 7. Explain how a database index improves query
performance. 8. What happens when I type a URL into my browser and press
Enter?

**C. Reasoning and problem-solving** 9. A train travels 120 km in 2
hours. What is its average speed? 10. If all roses are flowers and some
flowers fade quickly, can we conclude that all roses fade quickly?
Explain. 11. I have 8 balls, and one is heavier. How can I find it using
a balance scale in two weighings? 12. A shop offers 20% off a ₹2,000
item, followed by an additional 10% discount. What is the final price?

**D. Programming and computer science** 13. Write a Java method to check
whether a string is a palindrome. 14. Explain the difference between an
ArrayList and a LinkedList in Java. 15. What is a race condition? Give a
simple example. 16. Explain why Redis is often used as a cache.

**E. Practical advice and planning** 17. Create a beginner-friendly
3-day gym routine. 18. How should a student prepare for a technical
interview in 30 days? 19. Suggest a simple weekly budget for someone
earning ₹40,000 per month. 20. Give me a practical strategy to reduce
procrastination while studying.

**F. Instruction-following and constraints** 21. Explain cloud computing
in exactly three sentences. 22. Give five benefits of walking, using no
more than seven words per bullet. 23. Explain recursion without using
the word "function". 24. Compare Java and Python in a table with exactly
three rows.

**G. Creative and conversational** 25. Write a short motivational speech
for someone who failed an exam. 26. Explain smartphones as though you
were speaking to a person from the 16th century. 27. Write a humorous
conversation between a king and his advisor about Wi-Fi. 28. Describe a
rainy evening in a peaceful village.

**H. Multi-step tasks and robustness** 29. Explain how to build a simple
REST API in Java using Spring Boot, step by step. 30. I have ₹5,000 and
need a laptop accessory, a backpack, and a pair of headphones. Help me
allocate the budget. 31. Summarise the pros and cons of remote work,
then give a balanced recommendation. 32. Explain the difference between
encryption and hashing, then give one practical use case for each.

Keep this benchmark separate from the training data. Do not tune the
model on these exact questions or answers.

### Baseline measurements

Record for each prompt and run: - Model and model revision - Experiment
condition (vanilla or prompted) - Prompt and generated response -
Generation configuration - Input and output token counts - Time to first
token (TTFT), if measured - Total generation latency - Generation
throughput (output tokens per second) - Peak GPU VRAM and system RAM,
where measurable - Errors, truncation, or out-of-memory events

Use the same hardware, quantization, generation settings, and prompt set
when comparing conditions. Run a warm-up request and repeat timing runs
(for example, three times); report the median. Keep raw measurements as
well as summaries.

**Deliverable:** Baseline inference script and saved baseline results
(JSONL/CSV).

## 6. Phase 3 --- Dataset preparation

**Objective:** Create high-quality instruction-response examples that
teach the model to answer modern questions in Early Modern English.

### Example training record

**User:** Explain what an API is.

**Assistant:** An API, good sir, is a covenant betwixt two systems,
whereby each may request services and exchange tidings according to
rules agreed upon.

### Dataset requirements

The model should learn to: - Understand contemporary questions. -
Preserve factual meaning and useful detail. - Express answers in a
consistent Early Modern English-inspired style. - Handle technical and
non-technical subjects. - Follow formatting, length, and other explicit
constraints.

### Dataset workflow

1.  Identify public-domain or appropriately licensed source material.
2.  Collect or create modern question-and-answer pairs.
3.  Write or curate stylistic responses in Early Modern English.
4.  Review factual correctness and linguistic quality.
5.  Remove duplicates, low-quality examples, and repetitive templates.
6.  Format examples using the target model's chat template.
7.  Split into training, validation, and test sets.
8.  Keep the 32-question evaluation benchmark separate from all training
    and validation examples.

A reasonable initial target is 1,000--2,000 high-quality examples.
Quality and diversity matter more than raw quantity. Track source and
licensing information for each dataset component.

Suggested initial split: - Training: 80% - Validation: 10% - Test: 10%

**Deliverable:** Versioned dataset, preprocessing code, data-quality
report, and documented sources/licences.

## 7. Phase 4 --- Fine-tuning

**Objective:** Adapt the selected base model using supervised
fine-tuning and parameter-efficient training.

### Planned stack

  Tool                        Purpose
  --------------------------- ----------------------------------------
  Hugging Face Transformers   Model and tokenizer loading
  BitsAndBytes                4-bit quantization for QLoRA
  PEFT                        LoRA adapter configuration
  TRL                         Supervised fine-tuning with SFTTrainer
  Datasets                    Dataset loading and preprocessing
  Google Colab                Access to a training GPU

### Training workflow

1.  Select a model that is supported by the available Colab GPU.
2.  Load the base model in 4-bit if using QLoRA.
3.  Prepare the tokenizer and model chat template.
4.  Configure LoRA target modules and hyperparameters for that
    architecture.
5.  Format and tokenize the training and validation data.
6.  Train with SFTTrainer.
7.  Track training and validation loss.
8.  Save the adapter, tokenizer/configuration as appropriate, and
    training logs.
9.  Record the exact base model revision, package versions, hardware,
    and training configuration.

Record: - Training duration and GPU type - Peak GPU memory - Training
and validation loss - Trainable parameter count and percentage - Dataset
version and number of examples - Sequence length, batch size, gradient
accumulation, learning rate, epochs, and LoRA settings

Do not blindly copy architecture-specific settings or old package
versions from a tutorial. Check compatibility with Qwen3 and the
installed Transformers/TRL versions.

**Deliverable:** Trained LoRA adapter, checkpoints, configuration, and
training logs.

## 8. Phase 5 --- Post-training inference

**Objective:** Load the fine-tuned model and test what it learned.

For adapter-based inference:

``` text
Original base model
       +
Trained LoRA adapter
       |
       v
Fine-tuned model
```

Use Transformers and PEFT to load the original base model with the
adapter. Do not add the Shakespearean system prompt in the fine-tuned
condition; the purpose is to measure the style learned during training.

Run the exact same 32 benchmark questions with the same generation
configuration used in the baseline experiments.

**Deliverable:** Fine-tuned inference script and post-training results.

## 9. Phase 6 --- Evaluation and comparison

**Objective:** Determine whether fine-tuning improved style without
unacceptable losses in other capabilities.

### Response-quality metrics

Score responses on a 1--5 scale:

  -----------------------------------------------------------------------
  Metric                              What it measures
  ----------------------------------- -----------------------------------
  Factual correctness                 Whether claims and answers are
                                      correct

  Style consistency                   Whether the response convincingly
                                      uses the target style

  Instruction adherence               Whether explicit constraints are
                                      followed

  Clarity                             Whether a modern reader can
                                      understand the answer

  Completeness                        Whether all parts of the question
                                      are answered
  -----------------------------------------------------------------------

Use a documented rubric and human evaluation for at least an initial
sample. An LLM-as-judge can supplement human ratings, but should not be
treated as ground truth. If using an automated judge, keep its rubric
and model/version fixed and report that limitation.

### Performance metrics

Compare: - Time to first token - Total generation latency - Output
tokens per second - Peak VRAM and RAM - Model and adapter storage size -
Training time and compute requirements

### Suggested visualizations

-   Style score vs factual correctness
-   Vanilla vs prompted vs fine-tuned quality scores
-   Training and validation loss over steps
-   Tokens per second by model
-   Latency by model and experiment condition
-   Memory usage by model and quantization configuration

**Deliverable:** Evaluation tables, charts, qualitative examples, and an
analysis report.

## 10. Phase 7 --- Interactive demo (optional)

**Objective:** Make the results easy for others to try.

Build a small Streamlit application with: - A text box for modern
questions - A selector for vanilla, prompted, and fine-tuned variants -
Side-by-side response comparison - Display of latency and tokens per
second - Model and generation configuration details

Keep the demo separate from the core evaluation code so that benchmark
results remain reproducible.

**Deliverable:** Interactive ShakeLLMpeare demo.

## 11. Phase 8 --- Documentation and publication

**Objective:** Publish a reproducible engineering project.

The README should include: - Problem statement and research question -
Project architecture - Model choices and licences - Dataset sources,
preparation, and licences - Fine-tuning methodology and configuration -
Evaluation methodology and scoring rubric - Hardware and inference
configuration - Results, charts, and representative examples -
Limitations and future work - Reproduction instructions

### Suggested repository structure

``` text
ShakeLLMpeare/
├── configs/
│   ├── models.yaml
│   └── training.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_baseline_inference.ipynb
│   ├── 03_finetuning.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── inference.py
│   ├── benchmark.py
│   ├── evaluate.py
│   ├── metrics.py
│   └── dataset.py
├── adapters/
├── results/
│   ├── baseline/
│   ├── prompted/
│   └── finetuned/
├── app/
│   └── streamlit_app.py
├── reports/
├── requirements.txt
└── README.md
```

Do not commit large model weights, private credentials, or access tokens
to Git. Use model repository links and documented download instructions.
Decide separately whether adapters and datasets can be redistributed
under their licences.

## 12. Execution schedule

These are estimates, not deadlines:

  Milestone                         Estimated effort
  ------------------------------- ------------------
  Environment and model setup              1--2 days
  Baseline inference                       1--2 days
  Benchmark implementation                 1--2 days
  Dataset creation and review              3--5 days
  QLoRA fine-tuning                        1--2 days
  Post-training evaluation                 1--2 days
  Streamlit demo (optional)                2--3 days
  Documentation and publication            1--2 days

A focused first version may take approximately 2--3 weeks, depending on
dataset preparation, hardware availability, and debugging.

## 13. Questions the final project should answer

1.  Does prompting alone produce convincing Shakespearean English?
2.  Does fine-tuning improve stylistic consistency compared with
    prompting?
3.  Does fine-tuning affect factual correctness, clarity, or
    instruction-following?
4.  Can a smaller model achieve comparable quality?
5.  How much training time and compute does QLoRA require?
6.  What changes in inference latency, throughput, and memory usage?
7.  Does the fine-tuned model generalize to questions absent from its
    training data?

These questions should be answered with measured results, not
assumptions.

------------------------------------------------------------------------

## 14. Immediate action checklist

### First milestone: get the baseline running

-   [ ] Finish downloading Qwen3-4B-Instruct-2507.
-   [ ] Download one smaller alternative, such as Qwen3-1.7B or
    SmolLM3-3B.
-   [ ] Create the ShakeLLMpeare GitHub repository.
-   [ ] Set up a Python 3.12 virtual environment.
-   [ ] Install compatible inference dependencies.
-   [ ] Load Qwen3 using Transformers.
-   [ ] Generate and save the first vanilla response.
-   [ ] Create the 32-question benchmark JSONL file.
-   [ ] Implement latency, throughput, and memory logging.
-   [ ] Run vanilla and prompted baselines.

**First coding milestone:** Build a benchmark runner that accepts a
local model path, runs the fixed question set, and saves responses and
performance measurements to JSONL/CSV. This runner will later be reused
for the fine-tuned model.

------------------------------------------------------------------------

## Project success criteria

ShakeLLMpeare is complete when another person can: 1. Understand the
research question and methodology. 2. Reproduce the baseline inference
experiments. 3. Inspect the dataset and its provenance. 4. Reproduce or
inspect the fine-tuning configuration and adapter. 5. Run the same
evaluation benchmark. 6. Compare quality and performance across vanilla,
prompted, and fine-tuned conditions. 7. Try the model through the
optional demo.

**The central principle:** measure the effect of fine-tuning, rather
than merely demonstrating that the model can imitate Shakespearean
language.
