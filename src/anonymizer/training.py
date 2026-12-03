"""Fine-tuning: turn labeled character spans into token labels, then train.

Labels use the BIO scheme: B-PER starts a person, I-PER continues it, O is
outside any entity. Tokens that are not real text (padding, special tokens)
get -100, which the training loss ignores.
"""

from .config import MAX_CHUNK_TOKENS, MODEL_NAME
from .text import chunk_text


def encode(text, spans, tokenizer, label2id):
    """Tokenize `text` and give every token its BIO label id."""
    enc = tokenizer(text, return_offsets_mapping=True, truncation=False)
    labels, started = [], set()
    for start, end in enc["offset_mapping"]:
        if start == end:  # special token
            labels.append(-100)
            continue
        while start < end and text[start].isspace():
            start += 1
        tag = "O"
        for i, span in enumerate(spans):
            if start < span["end"] and end > span["start"]:
                tag = ("I-" if i in started else "B-") + span["entity_group"]
                started.add(i)
                break
        labels.append(label2id[tag])
    enc["labels"] = labels
    return enc


def build_examples(documents, tokenizer, label2id, max_tokens=MAX_CHUNK_TOKENS):
    """Chunk every document and encode each chunk as one training example."""
    examples = []
    for doc in documents:
        placed = 0
        for offset, chunk in chunk_text(doc.text, tokenizer, max_tokens):
            end = offset + len(chunk)
            inside = [{**s, "start": s["start"] - offset, "end": s["end"] - offset}
                      for s in doc.spans if s["start"] >= offset and s["end"] <= end]
            placed += len(inside)
            examples.append({"doc": doc.name, "text": chunk, "spans": inside,
                             **encode(chunk, inside, tokenizer, label2id)})
        if placed != len(doc.spans):
            raise ValueError(f"{doc.name}: an entity crosses a chunk boundary")
    return examples


def decode(example, id2label):
    """Turn an example's token labels back into a set of (start, end, label)."""
    spans = []
    for (start, end), label_id in zip(example["offset_mapping"], example["labels"]):
        if label_id == -100 or id2label[label_id] == "O":
            continue
        prefix, group = id2label[label_id].split("-")
        while start < end and example["text"][start].isspace():
            start += 1
        if prefix == "B" or not spans:
            spans.append([start, end, group])
        else:
            spans[-1][1] = end
    return {tuple(s) for s in spans}


def check_alignment(examples, id2label, verbose=True):
    """Round trip: labels -> tokens -> spans must give back the original spans."""
    bad = 0
    for ex in examples:
        gold = {(s["start"], s["end"], s["entity_group"]) for s in ex["spans"]}
        got = decode(ex, id2label)
        if gold != got:
            bad += 1
            if verbose:
                for s, e, g in sorted(gold - got):
                    print(ex["doc"], "| yours :", g, repr(ex["text"][s:e]))
                for s, e, g in sorted(got - gold):
                    print(ex["doc"], "| tokens:", g, repr(ex["text"][s:e]))
    if verbose:
        print("chunks with differences:", bad, "of", len(examples))
    return bad


def train(examples, base_model=MODEL_NAME, output_dir="models/ner-finetuned",
          epochs=5, learning_rate=2e-5, batch_size=4, weight_decay=0.01, seed=42):
    """Fine-tune `base_model` on the examples and save it (with its tokenizer)."""
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, Trainer,
                              TrainingArguments, set_seed)

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForTokenClassification.from_pretrained(base_model)
    data = [{k: e[k] for k in ("input_ids", "attention_mask", "labels")} for e in examples]
    args = TrainingArguments(
        output_dir=f"{output_dir}-checkpoints",
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        weight_decay=weight_decay,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=seed,
    )
    trainer = Trainer(model=model, args=args, train_dataset=data,
                      data_collator=DataCollatorForTokenClassification(tokenizer))
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
