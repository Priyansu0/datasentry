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
