# data-anonymization-ner

An educational project that anonymizes Spanish/English business documents (HR files, letters, chats, invoices). It combines three detectors:

1. **A NER model** from Hugging Face, `Davlan/xlm-roberta-base-ner-hrl`, fine-tuned on 16 hand-labeled documents. It finds people (`PER`), organizations (`ORG`) and places (`LOC`).
2. **Regular expressions** for fixed-format identifiers: IBAN, company tax ID (CIF), social security number (NAF), case numbers and employee codes.
3. **A company gazetteer** with aliases, for the few companies that appear under many spellings.

> **All data in this repository is synthetic.** Every person, company, IBAN and ID was invented for learning. The project is a study of the method, not a tool to trust with real personal data (see [Limitations](#limitations)).

```
Empleada: Rocío Jiménez Ordóñez (E037), de Ubrique.        Empleada: [PER] ([EMP]), de [LOC].
Expediente: 318/2025/CC/00417. IBAN ES76 0182 …   ──►     Expediente: [CASE]. IBAN [IBAN].
Enviado a Maison Valérie Dorlac SAS. CIF B11487302.        Enviado a [COMPANY]. CIF B11487302.
```

## What you can learn here

- The difference between anonymization and pseudonymization, and why recall matters more than precision.
- How to use a Hugging Face `token-classification` pipeline and read its character offsets.
- Why a generic model misses names (`Rocío`, `Jerez`) and splits others (`Puri`), and how rules and a gazetteer help.
- How to label your own data, split it into train/dev/test without leakage, and fine-tune a model (about 30 seconds on a laptop).
- How to evaluate honestly: strict P/R/F1 per label, character recall, and seen vs unseen names.

## Results

Scores come from running the three NER versions on the dev and test sets. They measure the **NER model and span repair only**. The regexes and the gazetteer are evaluated separately by the unit tests.

Strict F1 means the start, end and label must all match the hand label.

| Set | Version | F1 PER | F1 ORG | F1 LOC | F1 all | Labeled characters left visible |
|---|---|---|---|---|---|---|
| dev (86 entities) | baseline | 0.64 | 0.56 | 0.40 | 0.58 | 4.4 % |
| dev | baseline + repair | 0.87 | 0.77 | 0.88 | 0.85 | 3.9 % |
| dev | **fine-tuned + repair** | **0.95** | **0.79** | **0.92** | **0.91** | **1.5 %** |
| test (126 entities) | baseline | 0.77 | 0.49 | 0.32 | 0.62 | 4.3 % |
| test | baseline + repair | 0.87 | 0.60 | 0.74 | 0.80 | 3.7 % |
| test | **fine-tuned + repair** | **0.91** | **0.71** | **0.92** | **0.87** | **0.8 %** |

- **Fine-tuning helps most on `LOC` and `ORG`.** The base model rarely recognizes small Spanish towns or local companies.
- **On unseen names** (no word in common with the training set), the fine-tuned model fully hid 36 of 37 test entities.
- **`ORG` is the weakest label** and boundaries are the main error: the model often gets part of a name right, which still leaves characters visible.

Charts: [`docs/figures/`](docs/figures) (F1 by label, characters left visible, seen vs unseen).

### How to read these numbers

- The sets are tiny (86 and 126 entities) and synthetic, so a difference of a few points is noise.
- The test set was labeled blind and scored once, following a plan written down beforehand ("both models + repair"). On test, that plan tied with fine-tuned + repair on character recall and was worse on precision and F1. **Using fine-tuned + repair is a decision made after seeing the test results**, so the test numbers are slightly optimistic for that choice.
- The gazetteer aliases were found by searching the whole corpus, test files included. This does not affect the NER scores above, but it does mean the company detector was not tested on unseen companies.

## Project layout

```
data/
  split.json              which document is in train / dev / test
  annotations/{train,dev,test}/*.md   labeled documents, {{PER:Rocío}} style
src/anonymizer/
  config.py               model name, regex patterns, company aliases, redaction policy
  text.py                 normalize() and chunking by lines (the model reads 512 tokens)
  annotations.py          parse the {{LABEL:text}} marks into spans
  spans.py                merge, expand_to_words, join_neighbors, repair
  detectors.py            regex, gazetteer and model detectors, union()
  training.py             BIO encoding, alignment check, fine-tuning
  evaluation.py           strict P/R/F1, character recall, seen vs unseen
  pipeline.py             Anonymizer class and residual_check()
  plots.py                the charts (needs matplotlib)
tests/                    74 tests, none needs the model or a download
notebooks/anonymization_pipeline.ipynb   the whole pipeline, section by section
```

The notebook is the main entry point. The package holds the reusable code, so the notebook stays readable.

## Quickstart

Requires Python 3.11 or newer. Developed with Python 3.12, transformers 5.24, torch 2.15, on an Apple-silicon Mac.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[notebook,dev]"

pytest                       # 74 tests, a few seconds
jupyter lab notebooks/anonymization_pipeline.ipynb
```

Running the notebook downloads the base model (about 1 GB) and trains the fine-tuned one into `models/ner-finetuned`. The `models/` folder is git-ignored.

Training uses a fixed seed (42). It reproduced the same dev scores on the same machine. Results may differ slightly on other hardware or library versions.

## Usage

```python
from anonymizer import Anonymizer, load_ner, residual_check

ner = load_ner("models/ner-finetuned")
anonymizer = Anonymizer(model=ner)

text, mapping = anonymizer.anonymize("Rocío Jiménez (E037) vive en Ubrique. IBAN ES76 0182 5436 1102 0158 7743.")
print(text)      # [PER] ([EMP]) vive en [LOC]. IBAN [IBAN].
print(mapping)   # {'PER': ['Rocío Jiménez'], 'EMP': ['E037'], ...}
print(residual_check(text, mapping))   # [] if no replaced text survives anywhere in the output
```

Without a model, `Anonymizer()` still applies the regexes and the gazetteer.

For files with a header, `anonymize_document(raw)` keeps only `date`, `department`, `language`, `doc_type` and `access`, hides the author and drops the file path. `anonymize_corpus(src, out_dir)` writes the results under neutral names (`doc_001.md`) and returns the name-to-original index. It never writes that index to disk, because it would undo the anonymization.

### Policy decisions

These are choices, set in [`config.py`](src/anonymizer/config.py). Change them to fit your case.

- Placeholders are plain labels: `[PER]`, `[ORG]`, `[LOC]`, `[IBAN]`, `[NAF]`, `[CASE]`, `[EMP]`, `[COMPANY]`. They are not numbered, so the output does not show that two mentions are the same person.
- The company CIF is detected but **left visible** (`TO_REDACT` leaves it out).
- Employee codes such as `E037` are hidden.

## Limitations

- **Anonymization is not the same as safe.** The output hides names, places, organizations and fixed identifiers. It does not hide facts: a health condition, a date, a salary or a job title can still identify someone, especially in a small company.
- **A missed entity leaks.** Even at 99 % character recall, 1 % of the labeled characters stayed visible. Anything real needs human review.
- **Spans can cross line breaks.** The model sometimes extends a name over the next line, hiding a word like `Artesana`. This over-redacts and damages the layout, but it does not leak. Splitting spans at line breaks is a possible fix. It would need a new dev evaluation.
- **Not covered:** foreign company VAT numbers (`FR47852316904`), insurer numbers such as `Mutua nº 318`, and anything not in the patterns.
- **Small, synthetic, two-language data.** Real documents are messier. Expect lower scores.
- **Pseudonymization key.** The `mapping` returned by `anonymize()` reverses the process. Treat it as sensitive and never commit it (`.gitignore` excludes `anonymized/`, `*index*.json` and `private/`).

## Tips from building this

- Use `aggregation_strategy="simple"`. `"first"` gave wrong offsets and punctuation inside entities with this model.
- Run `normalize()` only if it preserves length. The code raises an error otherwise, because shifted offsets would redact the wrong characters.
- Replace spans from the end of the text to the start, so earlier offsets stay valid.
- Never tune rules or labels on test results. Look at dev errors only.

## License

[MIT](LICENSE). The software is provided as is, with no warranty. This matters here: do not rely on it to anonymize real personal data without human review.
