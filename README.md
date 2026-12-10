# Speaker Annotation

Finds out who says what in a novel: every line of direct speech gets a speaker.

This is part of a larger project to generate audiobooks automatically, in which each character
gets a voice of their own. Assigning speakers mostly takes text understanding. A line is often
labelled ambiguously or indirectly, as in “the man said” or “his mother asked”, and “the man” may
only be named much later in the book.

The approach is to have a small fine-tuned language model read the book front to back, one direct
speech segment at a time. The model creates and manages a character catalog. For each segment it
either assigns an existing character from the catalog, creates a new one, updates the description
of an entry, or decides that the segment is not speech.

## Usage

    pip install nltk
    ./annotate.py book.epub

The book is an `.epub` or a plain text file. The script needs:

- **Python 3.8 or newer** and **nltk**, for its sentence splitter.
- **llama.cpp's `llama-server`**. The script starts it itself. It takes the one on the `PATH`, or
  the one named by `$LLAMA_SERVER` or `--llama-server`.
- **The model**, 2.5 GB. It is downloaded from
  [Hugging Face](https://huggingface.co/Gradwanderung/speaker-annotation) on the first run and
  kept in `~/.cache/speaker_annotation`. `--model` or `$SPEAKER_MODEL` names a local `.gguf` file
  instead.

A reading is strictly sequential, because every answer goes into the next prompt. Each answer is
written down at once: stop with ctrl-c at any time, and the same command continues from there.

| option | |
|---|---|
| `--out FOLDER` | the folder to write; by default it is named after the book, in the current directory |
| `--limit N` | only the first N segments, as a check |
| `--model FILE` | a local `.gguf` file of the model, instead of the download |
| `--llama-server FILE` | the `llama-server` binary, if it is not the one on the `PATH` |
| `--server-args "..."` | more arguments for `llama-server`; `"-ngl 0"` runs on the CPU |

### Speed

A graphics card is strongly recommended. On a Radeon RX 7900 XT the model answers about 3.6
segments a second, which is roughly 12 minutes for a novel with 2,500 segments.

## Output

A folder named after the book:

| file | |
|---|---|
| `text.txt` | the book as the model reads it: one paragraph per line, speech in “ ” |
| `segments.jsonl` | every direct-speech segment as start and end offsets into `text.txt` |
| `answers.jsonl` | the model's answer to every segment, in order |
| `speakers.json` | the result |

`speakers.json` lists the characters that hold at least one line, most lines first, and the
speaker of every segment. `start` and `end` are character offsets into `text.txt`, without the
quotation marks. A segment with speaker `null` is quoted text that nobody says, such as a title or
a quoted word.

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

## Example

One context as the model sees it. The model reads the book one direct speech segment at a time and
answers for the segment between ▶ and ◀.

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

- `first` is always the first line of the prompt.
- `CATALOG` lists the characters found so far, in random order and under random ids. Both change
  with every prompt, so an id means nothing beyond this one prompt. The word after the id says how
  long ago that character last spoke (`now`, `near`, `far`, `past`). The book is told in the first
  person, so the narrator has an entry of his own, and his “I said” lines go to it.
- `PASSAGE` is about 200 words either side of the segment. Every earlier line in it carries a
  ◆id◆ mark saying who it was assigned to, or ◆-◆ for quoted text that is not speech, like the
  sign. The lines after the segment are not decided yet.
- `SEGMENT` repeats the text to attribute. Here the passage does not name the speaker of the
  segment: it follows from “She”, and from Mara having spoken two lines before.

The four possible answers:

| answer | meaning |
|---|---|
| `{"action":"assign","id":"c417"}` | the segment is spoken by that catalog entry |
| `{"action":"create","description":"the miller"}` | a speaker who is not in the catalog yet |
| `{"action":"update","id":"c417","description":"Mara, the innkeeper's daughter"}` | spoken by that entry, whose description is replaced |
| `{"action":"not_speech"}` | quoted text that nobody says |

The answer is held to a JSON schema while it is written, so a malformed answer, or an id that is
not in the catalog, cannot be produced.

## The model

[Gradwanderung/speaker-annotation](https://huggingface.co/Gradwanderung/speaker-annotation) is a
fine-tune of Qwen3-4B-Base, quantized to 4 bits for llama.cpp.

On ten modern novels it has not seen, read whole (34,621 segments), it reaches a mean B³ F1 of
86.2% and gives 86.7% of the segments the right speaker. The books differ a lot: the lowest is at
74.2% B³ F1, the highest at 94.5%. The reference labels for these books were made by a larger
language model. The model card has the details.

Limits:

- English novels only, and only direct speech in quotation marks.
- The most costly mistake is a second catalog entry for a character who already has one: every
  later line of that character can then go to either entry.
- A book with several first-person narrators is outside what the model was trained for; it keeps
  one narrator entry.
