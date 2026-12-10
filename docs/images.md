# Image datasets

DataSentry recognises the common folder layouts:

```
root/class/*.jpg                  # labels from folder names
root/split/class/*.jpg            # split = train / val / valid / test / ...
root/split/*.jpg                  # unlabeled, with splits
root/*.jpg                        # unlabeled
```

Every image is opened with Pillow (in parallel threads). DataSentry records its format, size, colour mode, MD5 hash, a 64-bit perceptual difference hash (dHash) and brightness statistics.

## Checks

- **Integrity**: empty, truncated and undecodable files, and extensions that don't match the content.
- **Duplicates**: byte-identical copies within a split; copies across splits (**confirmed leakage**); identical images under different classes (**label conflict**).
- **Near-duplicates**: images in different splits whose perceptual hashes differ by at most 5 of 64 bits and whose brightness is similar. This catches resized or re-encoded copies, and is reported as **suspected**.
- **Properties**: tiny images, extreme aspect ratios, mixed colour modes, mixed sizes, blank frames.
- **Labels**: class imbalance (on the training split), rare classes, empty class folders, unlabeled images, classes missing from a split, stray non-image files.

The near-duplicate search uses pigeonhole bucketing on hash chunks, so it does not compare every pair. It scales to hundreds of thousands of images.

## Labels from a CSV

If your labels live in a CSV (path, label), inspect the CSV as a table for label checks. Image checks will be added for that layout in a future release; see the roadmap.
