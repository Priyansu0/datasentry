# Text and LLM fine-tuning data

DataSentry checks free-text columns, chat fine-tuning files and the overlap between training and evaluation texts.

## Why it matters

Text data carries its own failure modes. Scraped text keeps its HTML. A wrong encoding turns `café` into `cafÃ©`. Copy-pasted documents are over-weighted. And when evaluation prompts also appear in the training data, benchmark scores measure memorisation instead of ability. Chat fine-tuning files add format errors that fine-tuning APIs reject outright, or silently train on.

## Text columns

Any column DataSentry classifies as free text (long, mostly unique strings) is checked for:

| Code | Finds |
|---|---|
| `text.duplicates` | repeated texts, including those that differ only in case, spacing or punctuation |
| `text.html` | tags (`<p>`, `<br>`) and entities (`&amp;`) left over from scraping |
| `text.encoding` | garbled sequences such as `Ã©`, `â€™` or `�` |
| `text.too_short` | values under 3 characters |
| `text.too_long` | values more than 20× the median length (and over 5,000 characters) |

## Chat fine-tuning files

```bash
datasentry inspect train.jsonl
```

Columns holding conversations are recognised automatically, in the OpenAI format (`{"messages": [{"role": ..., "content": ...}]}`) or the ShareGPT format (`{"conversations": [{"from": "human", "value": ...}]}`).

| Code | Finds |
|---|---|
| `chat.no_assistant_reply` | conversations with no assistant message: nothing to learn from |
| `chat.ends_with_user` | the final turn is not the assistant's, so it is never trained on |
| `chat.empty_message` | messages with no text |
| `chat.invalid_role` | roles other than system, user, assistant, tool, function or developer |
| `chat.turn_order` | two user or assistant turns in a row |
| `chat.duplicates` | identical conversations |
| `chat.unparsed` | values that are not valid conversations |

Personal data in messages is reported by the [privacy checks](privacy-checks.md).

## Contamination between splits

```bash
datasentry inspect ./data        # train.jsonl + test.jsonl
```

`leakage.text_overlap` reports evaluation texts or conversations that also occur in training, after ignoring case, whitespace and punctuation, even when other columns differ. Rows that are completely identical are reported by `leakage.split_overlap`.

## Hugging Face datasets

```bash
pip install datasets
datasentry inspect hf://imdb
```

```python
from datasets import load_dataset
import datasentry

datasentry.inspect(load_dataset("imdb"), target="label")
```

A `DatasetDict` is inspected split by split, so all the leakage checks between train and test apply.
