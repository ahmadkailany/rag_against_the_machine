*This project has been created as part of the 42 curriculum by akailany.*

# RAG against the machine

## Description

A **Retrieval-Augmented Generation** (RAG) system that answers questions about
the vLLM codebase. A language model only knows what it saw during training.
Instead of retraining it, we find the right pieces of the codebase and give
them to the model together with the question:

1. **Index**: read the files of `data/raw/`, cut them into chunks and save a
   searchable index.
2. **Retrieve**: find the chunks that best match the question (BM25).
3. **Generate**: `Qwen/Qwen3-0.6B` writes an answer from those chunks.

The quality of the search is measured with **recall@k**.

## Instructions

Requirements: Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

Put the vLLM repository in `data/raw/` (for example `data/raw/vllm-0.10.1/`)
and the datasets in `data/datasets/`.

```bash
make install    # install the dependencies
make run        # index the corpus
make debug      # index the corpus inside pdb
make lint       # flake8 and mypy
make clean      # remove the caches
```

Every command has the form `uv run python -m src <command> [options]`:

| Command | What it does |
|---|---|
| `index` | Build the index in `data/processed/` |
| `search` | Show the best sources of one question |
| `search_dataset` | Search every question of a dataset |
| `answer` | Answer one question and show its sources |
| `answer_dataset` | Answer every question of a search results file |
| `evaluate` | Print the recall@k of a search results file |

The first `answer` downloads the model from Hugging Face.

## Example usage

```bash
uv run python -m src index --max_chunk_size 2000

uv run python -m src search "How to serve LoRA adapters?" --k 3

uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

uv run python -m src answer "How to serve LoRA adapters?" --k 5

uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## System architecture

```
data/raw/ -> indexer.py -> chunking.py -> tokenizer.py -> bm25.py
                                                            |
                                                 data/processed/index.pkl
                                                            |
question  -> pipeline.py (score, folder weight, remove duplicates)
                 |
             best sources -> generator.py (Qwen3-0.6B) -> answer
```

| File | Role |
|---|---|
| `src/cli.py` | Commands, input checks and clean error messages |
| `src/models.py` | Pydantic models of the input and output files |
| `src/indexer.py` | Reads the corpus, builds, saves and loads the index |
| `src/chunking.py` | Cuts a file into chunks |
| `src/tokenizer.py` | Turns a text into words |
| `src/bm25.py` | Scores the chunks against a question |
| `src/pipeline.py` | Search and answer, for one question or a dataset |
| `src/generator.py` | Builds the prompt and runs the language model |
| `src/cache.py` | Saves the answers and reuses them for the same question |
| `src/api.py` | Local HTTP API: search and answer from a browser |
| `src/page.html` | Small web page that uses the API |
| `src/evaluate.py` | Computes recall@k |

## Chunking strategy

A chunk is a span `(start, end)` of characters in the original file. There are
two strategies, chosen by the file type:

* **Python**: cut before every `def`, `async def` and `class`.
* **Markdown and text**: cut before every title (`#` to `######`).

In both cases, a section longer than `max_chunk_size` is cut at line ends, and
small neighbour sections are glued together while they fit. A chunk is never
longer than 2000 characters.

An answer can sit on the border between two chunks. For this reason we also
add **overlap chunks**, which go from the middle of one chunk to the middle of
the next one.

## Retrieval method

The search uses **BM25**, written by hand in `src/bm25.py`. A chunk gets a high
score when it contains the words of the question, with three rules:

* a rare word counts more than a common one (idf);
* repeating a word helps less and less (`k1 = 1.5`);
* long chunks do not get an unfair advantage (`b = 0.75`).

The tokenizer splits `snake_case` and `camelCase` names, so a question about
"block size" can match `block_size`. The words of the file path are added to
each chunk, because file names say a lot about the content.

It also keeps the full name (`block_size`) and drops very common words
such as "what" and "the".

Ranking then has two more steps:

* chunks from `tests/`, `benchmarks/` and `examples/` have their score
  multiplied by 0.7, because they repeat the names of the real code;
* a chunk is skipped when more than half of it is already inside a better
  result.

## Performance analysis

Recall@k on the public datasets, with chunks of at most 2000 characters:

| Dataset | R@1 | R@3 | R@5 | R@10 | Required R@5 |
|---|---|---|---|---|---|
| docs, first version | 0.600 | 0.770 | 0.820 | 0.880 | |
| **docs, final** | **0.670** | **0.850** | **0.880** | **0.900** | 0.80 |
| code, first version | 0.374 | 0.636 | 0.768 | 0.828 | |
| **code, final** | **0.576** | **0.758** | **0.828** | **0.879** | 0.50 |

The final version adds the folder weight, the overlap chunks and the removal
of duplicates.

Speed on a laptop, without a GPU:

| Step | Time | Limit |
|---|---|---|
| Index the corpus (1969 files, 24317 chunks) | about 2 s | 5 min |
| Search 200 questions | about 20 s | 90 s |
| Answer one question of a dataset | about 13 s | |

## Design decisions

* **Spans instead of copies**: the index stores the position of each chunk,
  and the text is read again from the file when it is needed.
* **BM25 with plain dictionaries**: easy to read and to explain, and fast
  enough for the time limit.
* **Five sources for the model**: up to 10 sources are saved, but only the
  best 5 are given to the model, within 3000 tokens.
* **Greedy decoding**: the model always picks the most likely word, so the
  same question gives the same answer.
* **One error handler**: every command goes through `run_safely`, which prints
  a short message instead of a traceback.

## Challenges faced

* **Sections that are too long**: some functions are longer than 2000
  characters. They are cut again at line ends, and a single line that is still
  too long is cut by size.
* **Answers cut in two**: solved with overlap chunks. They return the same text
  more than once, so we also had to remove duplicates.
* **Tests ranked above the real code**: solved with the folder weight.
* **Too much context**: with 10 sources the small model gave a wrong answer to
  a question about LoRA. With 5 it answered correctly.
* **Answers from memory**: the prompt asks the model to use only the context,
  but a model this small does not always obey. It can still answer a general
  question, such as the capital of a country, from what it learned in training.

## Resources

* [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
* [Transformers documentation](https://huggingface.co/docs/transformers)
* [Python `re` documentation](https://docs.python.org/3/library/re.html)
* [Python Fire](https://github.com/google/python-fire),
  [pydantic](https://docs.pydantic.dev/) and
  [uv](https://docs.astral.sh/uv/)

## Use of AI

I used AI to learn and to experiment, to understand some of the errors I ran
into, and to explain the terms that were new to me in this project.

It also helped me with these parts of the project:

* **Writing and correcting** (`src/`): it helped me write and correct function
  names, wording and docstrings.
* **Math** (`src/bm25.py`): it helped me find the formula that measures how
  rare a word is (idf), and understand how to calculate it.
* **Organization**: the general structure of the project and its files.

## Bonus: answer cache

The `answer` command saves every answer in `data/processed/cache.json`. The key
is a hash of the model name, the system prompt, the question and the text of
the sources. If one of them changes, the old answer is not used.

| Same question | Time |
|---|---|
| First run | 14.8 s |
| Second run | 0.5 s |

## Bonus: local HTTP API

The project can also be used from a browser or from another program, without
the command line.

Build the index first, then start the server:

```bash
uv run python -m src index
uv run python -m src serve
```

The server runs on `http://127.0.0.1:8000`, only on this computer. Use
`--port 8001` to choose another port, and press `Ctrl + C` to stop it.

| Address | Result |
|---|---|
| `/` | A small web page to ask questions |
| `/search?q=What is LoRA&k=3` | The best sources, as JSON |
| `/answer?q=What is LoRA` | The answer and its sources, as JSON |
| `/docs` | A page to try the API (needs internet) |

`q` is the question. `k` is the number of sources (default: 10 for `/search`,
5 for `/answer`).

| Status code | Meaning |
|---|---|
| `200` | The request worked |
| `404` | `/answer` found no source for the question, or the address is wrong |
| `422` | Bad input: `q` is missing or empty, or `k` is not a number above 0 |

If `/search` finds nothing, it returns `200` with an empty list. The code `200`
does not mean that the answer is correct, only that the model wrote one.

The API uses the same search and answer functions as the command line. It loads
the index once, when it starts, so a search takes about 0.05 s.
