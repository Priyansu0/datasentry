# Privacy

- DataSentry runs **entirely locally**. Inspecting, comparing and checking data makes no network requests.
- There is **no telemetry**, analytics or crash reporting.
- HTML reports load `plotly.js` from `cdn.plot.ly` when you open them in a browser. Only the script is fetched; your data stays inside the file. Use `--offline` to embed the script and avoid that request entirely.
- Reports contain summary statistics and **example values** from your data, such as duplicated row indices, unusual values and image paths. **Personal data is masked** in every report by default (emails, card numbers, IBANs, SSNs, phone numbers, IP addresses); see [Personal data checks](privacy-checks.md). Masking is pattern-based, so still review a report before sharing it widely.
- Remote sources are fetched only when you ask for them: `https://` URLs are downloaded to a temporary file that is deleted afterwards, and `hf://` datasets go through the Hugging Face `datasets` library and its cache.
- The dashboard binds to `127.0.0.1` and stores history in memory, or in `DATASENTRY_CACHE_DIR` if you set it.
