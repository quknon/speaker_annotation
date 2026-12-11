# Speaker Annotation

Speaker Annotation is a project to work out automatically who is speaking in a novel. Each segment of direct speech is assigned a character.

A line is often labelled ambiguously or indirectly, as in “the man said” or “his mother asked”. Such a character may still speak multiple times and the assignment has to be inferred from context. A cloaked figure may speak a mysterious warning only for their identity to be revealed many chapters later, making it difficult to connect the direct speech to the same character.

The approach is to have a small fine-tuned language model read the book front to back, one direct speech segment at a time. The model creates and manages a character catalog. For each segment it either assigns an existing character from the catalog, creates a new one, updates the description of an entry, or decides that the segment is not speech.

This project provides weights for a fine-tune of Qwen3-4B. The training data was distilled from Claude Opus 5.5. Further, a Python script is provided to call the model with the context it was trained on. All code in this project was written with Claude Code. The measured accuracy of the fine-tune is approximately 86% with large variation between books.

## Usage

    pip install nltk
    ./annotate.py book.epub

The script requires:

- Python 3.8 or newer and nltk, for its sentence splitter.
- llama.cpp's `llama-server`. The script starts it itself. It takes the one on the `PATH`, or the one named by `$LLAMA_SERVER` or `--llama-server`.
- The model (Qwen3-4B fine-tune, 2.5 GB). It is downloaded from [Hugging Face](https://huggingface.co/Gradwanderung/speaker-annotation) on the first run and kept in `~/.cache/speaker_annotation`. `--model` or `$SPEAKER_MODEL` names a local `.gguf` file instead.

The input book is a plain text file or an epub. Only English is supported.

| option | |
|---|---|
| `--out FOLDER` | the folder to write; by default it is named after the book, in the current directory |
| `--limit N` | only the first N segments |
| `--model FILE` | a local `.gguf` file of the model, instead of the download |
| `--llama-server FILE` | the `llama-server` binary, if it is not the one on the `PATH` |
| `--server-args "..."` | more arguments for `llama-server` |

## Output

A folder named after the book:

| file | |
|---|---|
| `text.txt` | the book as the model reads it: one paragraph per line, speech in “ ” |
| `segments.jsonl` | every direct-speech segment as start and end offsets into `text.txt` |
| `answers.jsonl` | the model's answer to every segment, in order |
| `speakers.json` | the result |

`speakers.json` lists the characters that hold at least one line, most lines first, and the speaker of every segment. `start` and `end` are character offsets into `text.txt`, without the quotation marks. A segment with speaker `null` is quoted text that nobody says, such as a title or a quoted word.

```json
{
 "model": "catalog-v9-Q4_K_M.gguf",
 "characters": [
  {"id": "c001", "description": "first person narrator, Jonas", "lines": 412},
  {"id": "c002", "description": "Mara", "lines": 388},
  {"id": "c003", "description": "the innkeeper", "lines": 17}
 ],
 "segments": [
  {"i": 0, "start": 22, "end": 34, "speaker": null},
  {"i": 1, "start": 4865, "end": 4922, "speaker": "c001"},
  {"i": 2, "start": 6160, "end": 6172, "speaker": "c002"}
 ]
}
```

## Example Context

One context as the model sees it. The script iterates over every direct speech segment, prompting the model as follows:

```text
first

CATALOG
[c655 far] the innkeeper
[c417 now] Mara
[c082 now] first person narrator
[c230 past] Mara's brother

PASSAGE
The door stuck, as it always did in wet weather, and I had to put my shoulder to it.
“You are late,”◆c417◆ Mara said. She did not look up from the ledger.
“The road was washed out below the mill,”◆c082◆ I said, and shook the rain from my coat.
On the wall behind her hung the sign her father had painted, “No credit, no dogs.”◆-◆
“▶Then you will want something hot.◀” She was already reaching for the kettle.
“I would.”
“Sit by the stove. And take those boots off before you ruin the floor.”
I did as I was told. It was easier than arguing, and the stove was warm.

SEGMENT
Then you will want something hot.
```

The expected answer:

```json
{"action":"assign","id":"c417"}
```

How to read it:

- `first` is always the first line of the prompt. The model was trained to make a second corrective pass, which when evaluated did not improve accuracy. 
- `CATALOG` lists the characters found so far, in random order and under random ids. Both change with every prompt, so an id means nothing beyond this one prompt. The word after the id says how long ago that character last spoke (`now`, `near`, `far`, `past`). The book is told in the first person, so the narrator has an entry of his own, and his “I said” lines go to it.
- `PASSAGE` is about 200 words either side of the segment. Every earlier line in it carries a ◆id◆ mark saying who it was assigned to, or ◆-◆ for quoted text that is not speech, like the sign. The lines after the segment are not decided yet. The current direct speech segment is marked with ▶...◀.
- `SEGMENT` repeats the text to attribute. Here the passage does not name the speaker of the segment: it follows from “She”, and from Mara having spoken two lines before.

The four possible actions:

| action | effect |
|---|---|
| `{"action":"assign","id":"c417"}` | the segment is assigned to an existing character entry |
| `{"action":"create","description":"the miller"}` | the segment is assigned to a new entry which is created |
| `{"action":"update","id":"c417","description":"Mara, the innkeeper's daughter"}` | the segment is assigned to an existing entry whose description is updated |
| `{"action":"not_speech"}` | the segment is declared to not be spoken by a character |

The answer is held to a JSON schema while it is written, so a malformed answer, or an id that is not in the catalog, cannot be produced.

## Evaluation

Two numbers per run, each the mean over the books. **B³ F1** compares the groups of lines: all lines of one person should end up under one catalog entry, and lines of different people under different entries. **Accuracy** is the share of lines that got the right speaker.

The fine-tune is compared with two models that were not trained for the task. They get the same prompt, plus a system prompt of about 3,000 tokens that explains the scheme.

- **Qwen3-4B-Instruct**: the instruct model of the same family and size, run locally in the same way as the fine-tune.
- **DeepSeek V4 Pro**: a large hosted model (`deepseek-v4-pro-0813` through OpenRouter, reasoning effort low).

The models are run on a verification set made up of ten modern novels that the fine-tune has not seen. The reference labels were made by Claude Opus 5.5 agents run in Claude Code with general instructions. Based on some manual annotation and comparing with the PDNC annotated dataset, Opus has close to perfect accuracy. 

| Model | B³ F1 | Accuracy | Time per novel | Cost per novel |
|---|---|---|---|---|
| Qwen3-4B fine-tune | 86.2% | 86.7% | 20 min | |
| Qwen3-4B-Instruct | 30.9% | 33.9% | 18 min | |
| DeepSeek V4 Pro | 95.0% | 94.5% | 41 min | $1.00 |
| Claude Opus 5.5 | reference | reference | 2 min | $5.55 |

Our fine-tune achieves mediocre accuracy, but it is far ahead of Qwen3-4B-Instruct. The instruct model almost never creates a new catalog entry, indicating that it may not understand the instructions on how to use the harness.

DeepSeek V4 Pro was run through the harness, achieving more accuracy for what is still a small cost. Analysing the mistakes it makes, about 40% are due to the harness itself. The character descriptions are too vague or key information is missing from the shown window around the direct speech segment.

The most devastating mistakes in this setup are splitting a character over two entries or merging two characters together. Any issue with the character catalog propagates through the rest of the book. Managing character entries is also the part where the fine-tune struggles most, losing most of its accuracy.

If accuracy is important, running a far stronger model like Opus 5.5 is the better option.

## Development

This model is the last of more than ten fine-tunes, and the approach changed a lot along the way. The code was written by Claude Code.

I started with instruct models and a different idea. For each line I extracted the words that name its speaker, so “he said” gives “he”, and then tried to merge these mentions into characters. The extraction works reliably, but the merging never did. Asking a model whether two mentions belong to the same character sounds simple, yet even a local 27B model that only had to judge a single pair got it wrong too often to be of any use.

So I gave up on mentions and had the model read the book in sequence, the way a person would, keeping a catalog of characters as it goes. At first every entry had a description of about a hundred words, only twelve entries were shown at a time, and the model could search for the rest. Claude Opus wrote the descriptions as a teacher. That was expensive, and the descriptions still filled up with whatever happened to be going on in the scene.

In the end I cut the entries down to a name, or a few words for a character without one. Now the whole catalog fits into the prompt and no search is needed. Most later changes were small marks in the prompt, such as who spoke the earlier lines, or a word for how recently a character last spoke. That one word gained five points.

The training data changed as well. The first versions learned from PDNC, a set of annotated older novels. Due to the archaic language, even I often had trouble telling who is speaking. The final model was trained on modern novels that Claude Opus agents had labelled, with some rows written by Opus for rare actions and for recovering from the model's own mistakes.

Several things did not work. Adjusting the token probabilities with a probe made the results much worse. A second pass over the finished catalog looked promising on one version and gained nothing on the next. Synthetic rows for special cases, like a narrator who changes halfway through, partly hurt. A fine-tune of a 26B model was four points better than the 4B model of the same version, which was not enough to justify the size.

## Licence

The script is free to use, change and share under the MIT licence, see [LICENSE](LICENSE). The model weights are a fine-tune of [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) and are under the same licence as that model, Apache 2.0. Both allow any use, including commercial use.
