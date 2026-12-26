# Checks and issue codes

Issue codes are stable and can be used in `ignore`, `--ignore` and `--forbid`. Severity can depend on how much data is affected; the table shows the usual level. **C** = confirmed (a fact about the data), **S** = suspected (needs human judgement).

## Tabular: per split

| Code | Detector | Usual severity | | What it means |
|---|---|---|---|---|
| `missing.high` | missing_values | warning / critical | C | ≥ 5% (warning) or ≥ 40% (critical) of a column is missing |
| `missing.low` | missing_values | info | C | columns with a few missing values (grouped) |
| `missing.empty_column` | missing_values | warning | C | column is entirely empty |
| `missing.target` | missing_values | warning / critical | C | rows without a label |
| `missing.disguised` | missing_values | warning | C | placeholders like `"N/A"`, `"?"`, `"null"`, rare `"unknown"` |
| `missing.sentinel` | missing_values | warning | S | numeric codes like `-999` far outside the real range |
| `missing.sparse_rows` | missing_values | warning | C | rows with more than half their fields empty |
| `duplicates.rows` | duplicates | warning / critical | C | exact duplicate rows |
| `duplicates.ignoring_ids` | duplicates | warning | C | rows identical except for an ID column |
| `duplicates.conflicting_labels` | duplicates | warning | C | identical features, different labels |
| `duplicates.columns` | duplicates | warning | C | a column is an exact copy of another |
| `types.mixed` | data_types | warning | C | a column mixes Python types |
| `types.numeric_as_text` | data_types | info | C | numbers stored as strings |
| `types.invalid_numbers` | data_types | warning | C | a numeric column with a few non-numeric values |
| `types.dates_as_text` | data_types | info | C | dates stored as strings |
| `types.constant` | data_types | warning | C | a single value in every row |
| `types.near_constant` | data_types | info | C | ≥ 99% one value |
| `types.inconsistent_categories` | data_types | warning | C | `"Paris"` / `"paris "` / `"PARIS"` |
| `types.high_cardinality` | data_types | info | C | a categorical column with very many distinct values |
| `types.identifier` | data_types | info | C | the column looks like an ID |
| `outliers.extreme` | outliers | info / warning | S | values beyond 3×IQR (on a log scale for skewed positive data) |
| `outliers.heavy_tail` | outliers | info | S | more than 5% beyond the fences, which suggests a skewed distribution |
| `outliers.infinite` | outliers | critical | C | `inf` / `-inf` values |
| `imbalance.ratio` | imbalance | warning / critical | C | majority:minority ≥ 3 (warning) or ≥ 20 (critical) |
| `imbalance.rare_classes` | imbalance | warning | C | classes with fewer than 10 rows |
| `imbalance.single_class` | imbalance | critical | C | only one class present |
| `leakage.target_proxy` | leakage | critical | S | one feature predicts the target almost perfectly |
| `leakage.id_predicts_target` | leakage | warning | S | ID ranges line up with the target |
| `leakage.name_echo` | leakage | warning | S | a column name contains the target name |
| `leakage.sorted_by_target` | leakage | warning | C | rows are ordered by label |
| `structure.empty` | structure | critical | C | no rows |
| `structure.small` | structure | info | C | fewer than 100 rows |
| `structure.wide` | structure | info | C | fewer than 5 rows per feature |
| `structure.index_column` | structure | warning | C | `Unnamed: 0`, a saved pandas index |
| `structure.column_names` | structure | info | C | whitespace or line breaks in column names |
| `correlation.redundant` | correlation | info | C | \|Spearman\| ≥ 0.98 between two features |
| `labels.suspected_errors` | label_errors | warning | S | rows whose label almost none of their nearest neighbours share; only reported when the features predict the label with ≥ 75% balanced accuracy |
| `privacy.email` | privacy | warning | C | a column of email addresses |
| `privacy.card` | privacy | critical | C | payment card numbers (Luhn checksum verified) |
| `privacy.iban` | privacy | critical | C | bank account numbers (IBAN checksum verified) |
| `privacy.ssn` | privacy | critical | S | US Social Security numbers (format only) |
| `privacy.phone` | privacy | warning | S | phone numbers |
| `privacy.ip` | privacy | warning | C | IPv4 addresses |
| `privacy.in_text` | privacy | warning / critical | C / S | personal data inside free text |
| `privacy.sensitive_columns` | privacy | info / warning | S | column names such as `date_of_birth`, `passport`, `api_key` |
| `secrets.credentials` | security | critical | C / S | API keys (AWS, GitHub, Slack, Stripe, Google), JSON web tokens and private keys are confirmed; `password=…` style assignments are suspected |
| `secrets.confidential_text` | security | warning | S | free text with markers such as "confidential" or "internal use only" in at least three rows |
| `text.duplicates` | text_quality | warning | C | repeated texts, also ignoring case, spacing and punctuation |
| `text.html` | text_quality | warning | C | HTML tags or entities left in text |
| `text.encoding` | text_quality | warning | C | garbled characters (`Ã©`, `â€™`) from a wrong encoding |
| `text.too_short` | text_quality | warning | C | texts under 3 characters |
| `text.too_long` | text_quality | info | C | texts over 20× the median length (and 5,000 characters) |
| `chat.unparsed` | chat_format | warning | C | values in a chat column that are not valid conversations |
| `chat.empty_message` | chat_format | warning | C | a message with no text |
| `chat.invalid_role` | chat_format | warning | C | roles other than system / user / assistant / tool |
| `chat.no_assistant_reply` | chat_format | critical | C | nothing for the model to learn from |
| `chat.ends_with_user` | chat_format | warning | C | the last turn is never trained on |
| `chat.turn_order` | chat_format | info | C | two user or assistant turns in a row |
| `chat.duplicates` | chat_format | warning | C | identical conversations |

## Tabular: across splits

These run when the dataset has recognisable train/validation/test splits.

| Code | Usual severity | | What it means |
|---|---|---|---|
| `leakage.split_overlap` | critical | C | identical rows in train and another split |
| `leakage.split_feature_overlap` | warning | C | same features (different label or ID) across splits |
| `leakage.entity_overlap` | warning | S | the same ID value appears in several splits |
| `leakage.temporal_overlap` | info | S | test dates fall inside the training period |
| `splits.schema_mismatch` | critical / warning | C | columns missing or extra in a split |
| `splits.type_mismatch` | warning | C | a column's type differs between splits |
| `splits.unseen_categories` | warning / info | C | categories in test that never occur in train |
| `splits.feature_shift` | warning | S | feature distributions differ significantly (PSI ≥ 0.25) |
| `splits.label_shift` | warning | C | class proportions differ between splits |
| `leakage.text_overlap` | critical | C | the same text (ignoring case and punctuation) in train and another split, although the rows differ |

## Data contracts

These run when you pass a baseline (`--baseline FILE`, `baseline=` in Python or in `datasentry.toml`). See [Data contracts](contracts.md).

| Code | Usual severity | | What it means |
|---|---|---|---|
| `contract.missing_column` | critical | C | a column in the baseline is missing |
| `contract.type_changed` | critical | C | a column's type changed (e.g. number → text) |
| `contract.missing_increase` | warning | C | missing values rose well above the baseline |
| `contract.out_of_range` | warning / info | C | values outside the baseline range (plus a 10% margin) |
| `contract.unseen_categories` | warning / info | C | categories the baseline never saw |
| `contract.drift` | warning / info | S | distribution moved away from the baseline (PSI ≥ 0.10 / 0.25) |
| `contract.new_column` | info | C | a column the baseline does not have |

## Images

| Code | Usual severity | | What it means |
|---|---|---|---|
| `images.corrupt` | critical | C | empty, truncated or undecodable files |
| `images.extension_mismatch` | info | C | e.g. JPEG data saved as `.png` |
| `images.duplicates` | warning | C | byte-identical images in the same split |
| `leakage.image_split_overlap` | critical | C | byte-identical images in different splits |
| `leakage.image_near_duplicates` | warning | S | perceptual-hash matches (resized or re-encoded) across splits |
| `images.conflicting_labels` | critical | C | the same image in several class folders |
| `images.tiny` | warning | C | a side shorter than 32 px |
| `images.aspect_ratio` | info | C | more than 4:1 |
| `images.mixed_modes` | warning / info | C | RGB / L / RGBA / P mixed |
| `images.mixed_sizes` | info | C | several resolutions |
| `images.blank` | warning | S | flat, single-colour images |
| `images.unlabeled` | warning | C | images outside class folders |
| `images.empty_class_folder` | warning | C | a class folder with no images |
| `images.classes_missing_from_train` | critical | C | a split has classes that train lacks |
| `images.classes_missing_from_split` | warning | C | a split lacks some training classes |
| `images.non_image_files` | info | C | stray non-image files |

Class balance for image datasets uses the same `imbalance.*` codes.

## Files

These run on zip archives and folders with at least two files, whatever the file type. See [File checks](file-names-and-sizes.md).

| Code | Usual severity | | What it means |
|---|---|---|---|
| `files.unreadable` | critical | C | a table in the folder cannot be read |
| `files.empty` | critical | C | a file has 0 bytes |
| `files.size_mismatch` | critical | C | most files in the folder have exactly one size and this one does not, e.g. a cut-off capture (warning for images) |
| `files.wrong_content` | critical | C | the content does not match the extension: an HTML error page saved as `.npy`, binary data in a `.csv`, a PNG named `.jpg` (warning) |
| `files.missing_partner` | warning | C | `12.bin` without the `12.json` that the other recordings have, or an image without its label |
| `files.size_outliers` | warning | S | a file is far smaller or larger than its neighbours (C when `file_size_ratio` is set) |
| `files.sequence_gaps` | warning | S | numbers missing from numbered files |
| `files.repeated_numbers` | warning | C | the same number twice, e.g. `img_1` and `img_001` |
| `files.leftover_copies` | warning | S | `photo (1).jpg` next to `photo.jpg` |
| `files.unpadded_numbers` | info | C | no leading zeros, so 10 sorts before 2 |
| `files.mixed_names` | info | S | a few files do not follow the naming pattern of the rest |
| `files.unexpected_types` | info | S | a `.docx` among 500 `.bin` files |
| `files.duplicate_content` | warning | C | two files have exactly the same bytes (critical when their names say different settings, so one label is wrong) |
| `files.blank_content` | critical | C | a file is one byte value repeated, such as all zeros: the recording or copy failed |
| `files.zero_padded` | warning | S | a file ends in a long run of zeros that the others do not have: a recording cut short and filled up |
| `files.content_outliers` | warning | S | a file's bytes differ sharply from the other recordings of its setting or folder, e.g. a saturated receiver |
| `files.distinct_settings` | info | S | every recording of one setting differs from the rest in the same way, e.g. a baseline with the sensor off |
| `files.missing_combinations` | warning | S | names combine settings (`F59.5 2Tx`) and one combination has no files |
| `files.uneven_repeats` | warning | S | most settings were recorded 3 times (`x`, `x (2)`, `x (3)`) and this one fewer or more |
| `files.inconsistent_spelling` | warning | C | a name part is written `1tx` in a few files and `1Tx` in the rest |
| `files.case_clash` | warning | C | names that differ only in capital letters, so one is lost on Windows and macOS |
| `files.awkward_names` | info | C | commas, semicolons, quotes or similar in file or folder names |

## PyTorch datasets

| Code | Usual severity | | What it means |
|---|---|---|---|
| `torch.load_errors` | critical | C | `__getitem__` raised |
| `torch.non_finite` | critical | C | NaN or Inf in inputs |
| `torch.inconsistent_shapes` | warning | C | inputs cannot be batched by the default collate |
| `torch.mixed_dtypes` | warning | C | several dtypes |
| `torch.inconsistent_scale` | warning | S | some inputs in [0, 1], others in [0, 255] |
| `torch.constant_inputs` | warning | S | zero-variance inputs |
| `torch.duplicates` | warning | C | identical inputs |
