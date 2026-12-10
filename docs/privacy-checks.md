# Personal data checks

DataSentry looks for personal data in every table it inspects and masks it in every report.

## Why it matters

- **Models memorise training data.** Language models in particular can repeat emails, phone numbers and card numbers they saw during training.
- **Sharing personal data has legal weight.** GDPR, CCPA and HIPAA restrict how it may be stored, shared and processed.
- **It spreads.** Data copied into a training set, a notebook or a CI artifact is hard to recall later.

Finding it before you train or share is much cheaper than finding it afterwards.

## What is detected

| Code | Finds | How it avoids false alarms |
|---|---|---|
| `privacy.email` | email addresses | at least half the column must be emails |
| `privacy.card` | payment card numbers | 13–19 digits **and** a valid Luhn checksum |
| `privacy.iban` | bank account numbers | a valid ISO 7064 IBAN checksum |
| `privacy.ssn` | US Social Security numbers | excludes impossible ranges (000, 666, 9xx); marked *suspected* |
| `privacy.phone` | phone numbers | needs a `+` or separators and 9–15 digits; rejects dates, timestamps, amounts and IDs; *suspected* |
| `privacy.ip` | IPv4 addresses | valid octets only |
| `privacy.in_text` | any of the above inside free text | at least 3 rows and 0.5% of values |
| `privacy.sensitive_columns` | names like `first_name`, `date_of_birth`, `passport`, `zip_code`, `religion`, `api_key` | whole-word matching on the column name; *suspected* |

Card numbers and IBANs are *critical* because their exposure causes direct financial harm. A credential-like column (`password`, `api_key`, `token`) raises the name-based finding to a warning.

## Reports never contain the data itself

After the checks run, DataSentry:

1. masks every value shown for a column found to hold personal data (top values and chart labels), and
2. scans all issue titles, descriptions, examples and details, masking anything that looks like personal data.

An email shows as `j***@e***.com`, a card as `****1111`. Reports are therefore safe to attach to tickets or upload as CI artifacts. If your reports never leave a trusted environment and you want raw values, turn masking off:

```toml
# datasentry.toml
redact = false
```

```python
datasentry.inspect("data.csv", redact=False)
```

## What to do about a finding

- **Drop** the column if the model does not need it.
- **Pseudonymise** it with a salted hash if you need it to join or deduplicate. The issue's fix snippet shows how.
- **Generalise** it: birth year instead of birth date, region instead of postcode.
- **Redact** personal data inside free text before training a language model.

## Limits

Pattern matching cannot find everything. Names, street addresses and free-form identifiers are only caught through column names. Treat a clean privacy result as "no obvious personal data", not as proof that there is none.
