"""Sample datasets with known, deliberately planted problems.

Every dataset is synthetic and generated deterministically, so you can see
exactly what DataSentry finds and check that it finds nothing in clean data.

    datasentry demo                       # writes ./datasentry-demo and inspects it
    python -m datasentry.demo --out data  # just write the files
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def clean_flowers(rng: np.random.Generator, n: int = 450) -> pd.DataFrame:
    """A clean, balanced 3-class dataset — the 'good' baseline."""
    species = np.repeat(["setosa", "versicolor", "virginica"], n // 3)
    centers = {"setosa": (5.0, 3.4, 1.5, 0.2), "versicolor": (5.9, 2.8, 4.3, 1.3), "virginica": (6.6, 3.0, 5.6, 2.0)}
    rows = [np.array(centers[s]) + rng.normal(0, [0.35, 0.3, 0.45, 0.2]) for s in species]
    df = pd.DataFrame(rows, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"]).round(2)
    df["species"] = species
    return df.sample(frac=1, random_state=1).reset_index(drop=True)


def messy_customers(rng: np.random.Generator, n: int = 2000) -> pd.DataFrame:
    """Customer table with missing values, duplicates, mixed types and outliers."""
    df = pd.DataFrame({
        "customer_id": np.arange(10_000, 10_000 + n),
        "age": rng.normal(41, 12, n).clip(18, 90).round(),
        "income": rng.lognormal(10.6, 0.45, n).round(2),
        "country": rng.choice(["Germany", "France", "Spain", "Italy"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "plan": rng.choice(["basic", "pro", "enterprise"], n, p=[0.6, 0.3, 0.1]),
        "monthly_spend": rng.gamma(2.0, 30.0, n).round(2),
        "support_tickets": rng.poisson(1.2, n),
        "signup_date": pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
        "region_code": 7,
    })
    df["signup_date"] = df["signup_date"].dt.strftime("%Y-%m-%d")
    df["spend_eur_cents"] = df["monthly_spend"] * 100  # redundant feature
    df.loc[rng.choice(n, 300, replace=False), "income"] = np.nan  # 15% missing
    df.loc[rng.choice(n, 60, replace=False), "age"] = -999  # sentinel
    df.loc[rng.choice(n, 4, replace=False), "monthly_spend"] = [25_000, 31_000, 47_500, 88_000]  # typos
    variants = rng.choice(n, 120, replace=False)
    df.loc[variants[:60], "country"] = "germany "
    df.loc[variants[60:], "country"] = "FRANCE"
    df["referral"] = rng.choice(["friend", "ad", "search", "unknown", "N/A"], n, p=[0.3, 0.3, 0.2, 0.15, 0.05])
    df["churned"] = (rng.random(n) < 0.18).astype(int)
    df = pd.concat([df, df.sample(80, random_state=2)], ignore_index=True)  # duplicates
    return df


def leaky_loans(rng: np.random.Generator, out: Path, n: int = 3000) -> None:
    """Train/test split with overlapping rows, a leaked feature and entity leakage."""
    df = pd.DataFrame({
        "applicant_id": rng.integers(1, 1800, n),  # repeated applicants
        "loan_amount": rng.lognormal(9.5, 0.6, n).round(-1),
        "term_months": rng.choice([12, 24, 36, 60], n),
        "credit_score": rng.normal(680, 60, n).clip(300, 850).round(),
        "employment_years": rng.exponential(5, n).round(1),
        "purpose": rng.choice(["car", "home", "education", "business", "other"], n),
    })
    logit = -4 + 0.006 * (700 - df["credit_score"]) * 10 / 6 + 0.00002 * df["loan_amount"]
    df["defaulted"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    # Leakage: collections status is only known *after* a default happens.
    df["collections_status"] = np.where(df["defaulted"] == 1, "in_collections", "none")
    flip = rng.choice(n, 20, replace=False)
    df.loc[flip, "collections_status"] = "none"
    df = df.sample(frac=1, random_state=3).reset_index(drop=True)
    train, test = df.iloc[:2400].copy(), df.iloc[2400:].copy()
    test = pd.concat([test, train.sample(90, random_state=4)], ignore_index=True)  # overlap
    test.loc[test.sample(25, random_state=5).index, "purpose"] = "crypto"  # unseen category
    folder = out / "loans"
    folder.mkdir(parents=True, exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)


def imbalanced_fraud(rng: np.random.Generator, n: int = 5000) -> pd.DataFrame:
    """Highly imbalanced transactions, sorted by label (a common export mistake)."""
    fraud = rng.random(n) < 0.012
    df = pd.DataFrame({
        "amount": np.where(fraud, rng.lognormal(6, 1.2, n), rng.lognormal(3.5, 1.0, n)).round(2),
        "hour": rng.integers(0, 24, n),
        "merchant_category": rng.choice(["grocery", "travel", "electronics", "fuel", "online"], n),
        "card_present": rng.choice([True, False], n, p=[0.7, 0.3]),
        "distance_from_home_km": rng.exponential(20, n).round(1),
        "is_fraud": fraud.astype(int),
    })
    df.loc[df.sample(5, random_state=6).index, "amount"] = np.inf  # bad division upstream
    return df.sort_values("is_fraud").reset_index(drop=True)


def customers_v2(rng: np.random.Generator, base: pd.DataFrame) -> pd.DataFrame:
    """A 'next month' version of customers with drift and a schema change."""
    df = base.drop_duplicates().copy()
    df = df.drop(columns=["region_code"])
    df["income"] = df["income"] * 1.25  # currency or inflation change
    df["plan"] = rng.choice(["basic", "pro", "enterprise", "trial"], len(df), p=[0.35, 0.3, 0.1, 0.25])
    df["age"] = df["age"].replace(-999, np.nan)
    df["nps_score"] = rng.integers(0, 11, len(df))
    df["churned"] = (rng.random(len(df)) < 0.30).astype(int)
    return df


def image_dataset(rng: np.random.Generator, out: Path) -> None:
    """Shapes dataset with corrupt files, cross-split duplicates, a tiny image and an empty class."""
    from PIL import Image, ImageDraw

    root = out / "shapes"
    if root.exists():
        shutil.rmtree(root)
    plan = {"train": {"circle": 40, "square": 40, "triangle": 12}, "test": {"circle": 10, "square": 10, "triangle": 4}}

    def draw(shape: str, size: int = 64) -> Image.Image:
        bg = tuple(int(x) for x in rng.integers(150, 255, 3))
        fg = tuple(int(x) for x in rng.integers(0, 120, 3))
        img = Image.new("RGB", (size, size), bg)
        d = ImageDraw.Draw(img)
        s = size / 64
        x0, y0 = (int(v * s) for v in rng.integers(2, 20, 2))
        x1, y1 = (int(size - v * s) for v in rng.integers(2, 20, 2))
        x1, y1 = max(x1, x0 + 2), max(y1, y0 + 2)
        if shape == "circle":
            d.ellipse([x0, y0, x1, y1], fill=fg)
        elif shape == "square":
            d.rectangle([x0, y0, x1, y1], fill=fg)
        else:
            d.polygon([(int(rng.integers(x0, x1)), y0), (x0, y1), (x1, y1)], fill=fg)
        noise = rng.integers(0, 25, (size, size, 3), dtype=np.uint8)
        img = Image.fromarray(np.clip(np.asarray(img, dtype=np.int16) + noise - 12, 0, 255).astype(np.uint8))
        return img

    saved: list[Path] = []
    for split, classes in plan.items():
        for cls, count in classes.items():
            folder = root / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                path = folder / f"{cls}_{i:03d}.png"
                draw(cls).save(path)
                saved.append(path)
    (root / "train" / "hexagon").mkdir(parents=True, exist_ok=True)  # empty class
    (root / "train" / "circle" / "broken_001.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)
    (root / "train" / "square" / "empty.jpg").write_bytes(b"")
    shutil.copy(root / "train" / "circle" / "circle_000.png", root / "test" / "circle" / "leaked_circle.png")
    shutil.copy(root / "train" / "square" / "square_001.png", root / "test" / "square" / "leaked_square.png")
    shutil.copy(root / "train" / "triangle" / "triangle_002.png", root / "train" / "square" / "mislabeled.png")
    draw("circle", 12).save(root / "train" / "circle" / "thumbnail.png")
    draw("square").convert("L").save(root / "train" / "square" / "grayscale.png")
    (root / "train" / "labels_notes.txt").write_text("annotator notes\n")


def support_tickets(rng: np.random.Generator, n: int = 800) -> pd.DataFrame:
    """Support tickets with personal data, repeated messages and leftover HTML."""
    topics = {
        "billing": ["I was charged twice for my subscription this month",
                    "My invoice shows the wrong amount, please correct it",
                    "Can I get a refund for the annual plan I bought by mistake"],
        "delivery": ["My parcel has not arrived after two weeks of waiting",
                     "The courier left the package at the wrong address yesterday",
                     "Tracking says delivered but I never received the order"],
        "account": ["I cannot log in after resetting my password today",
                    "Please delete my account and all of my personal data",
                    "The two factor code never arrives on my phone"],
    }
    labels = rng.choice(list(topics), n, p=[0.4, 0.35, 0.25])
    details = ["thanks", "this is urgent", "second time asking", "order 5512", "please help", "since Monday"]
    messages = [f"{rng.choice(topics[t])}, {rng.choice(details)} (ref {rng.integers(1000, 99999)})." for t in labels]
    for i in rng.choice(n, 24, replace=False):  # personal data inside free text
        messages[i] = messages[i][:-1] + f" Call me on +44 20 7946 {rng.integers(1000, 9999)}."
    for k, i in enumerate(rng.choice(n, 30, replace=False)):  # copy-pasted tickets
        messages[i] = messages[k].upper()
    for i in rng.choice(n, 20, replace=False):  # scraped from the web form
        messages[i] = f"<p>{messages[i]}<br></p>"
    names = ["alex", "sam", "kim", "lee", "max", "ana", "joe", "eva"]
    return pd.DataFrame({
        "ticket_id": np.arange(1, n + 1),
        "customer_email": [f"{rng.choice(names)}.{rng.integers(10, 999)}@example.com" for _ in range(n)],
        "message": messages,
        "topic": labels,
    })


def app_logs(rng: np.random.Generator, n: int = 1200) -> pd.DataFrame:
    """An application log export with leaked credentials, personal data and confidential notes.

    Every key and token is randomly generated and only shaped like the real formats.
    """
    alnum = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"))
    upper = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"))

    def rand(chars: np.ndarray, k: int) -> str:
        return "".join(rng.choice(chars, k))

    endpoints = ["/api/orders", "/api/login", "/api/invoices", "/api/search", "/api/profile"]
    ok = ["request completed", "cache hit", "retrying upstream call", "rate limit close", "slow query logged"]
    messages = [f"{rng.choice(ok)} in {rng.integers(5, 900)} ms" for _ in range(n)]
    leaks = rng.choice(n, 40, replace=False)
    for k, i in enumerate(leaks):
        kind = k % 4
        if kind == 0:
            messages[i] = f"upstream auth failed for key AKIA{rand(upper, 16)}, retrying"
        elif kind == 1:
            messages[i] = f"debug: connecting with password={rand(alnum, 12)} to billing-db"
        elif kind == 2:
            messages[i] = f"webhook sent with token ghp_{rand(alnum, 36)}"
        else:
            messages[i] = f"session eyJ{rand(alnum, 20)}.eyJ{rand(alnum, 30)}.{rand(alnum, 24)} expired"
    notes = [""] * n
    for i in rng.choice(n, 18, replace=False):
        notes[i] = "CONFIDENTIAL - internal use only: customer is on the enterprise discount list"
    names = ["alex", "sam", "kim", "lee", "max", "ana", "joe", "eva"]
    start = np.datetime64("2026-11-01T00:00:00")
    return pd.DataFrame({
        "timestamp": (start + rng.integers(0, 30 * 86400, n).astype("timedelta64[s]")).astype(str),
        "user_email": [f"{rng.choice(names)}.{rng.integers(10, 999)}@example.com" for _ in range(n)],
        "client_ip": [f"10.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}" for _ in range(n)],
        "endpoint": rng.choice(endpoints, n),
        "status": rng.choice([200, 200, 200, 201, 401, 404, 500], n),
        "message": messages,
        "operator_note": [v or None for v in notes],
    })


def chat_finetune(rng: np.random.Generator, out: Path, n: int = 300) -> None:
    """A chat fine-tuning file (OpenAI format) with malformed conversations."""
    questions = ["How do I reset my password?", "What are your opening hours?", "Can I change my order?",
                 "Do you ship to Canada?", "How do I cancel my plan?", "Where is my invoice?"]
    answers = ["Go to Settings, then Security, and choose Reset password.",
               "We are open 9:00 to 17:00, Monday to Friday.",
               "Yes, until it ships. Open the order and choose Edit.",
               "Yes, we ship to Canada in 5 to 7 working days.",
               "Open Billing and choose Cancel plan; it stays active until the period ends.",
               "Invoices are under Billing, then History."]
    rows = []
    for k in range(n):
        q = int(rng.integers(len(questions)))
        msgs = [{"role": "system", "content": "You are a helpful support assistant."},
                {"role": "user", "content": f"{questions[q]} (customer {k})"},
                {"role": "assistant", "content": answers[q]}]
        if k % 60 == 1:
            msgs = msgs[:2]  # no assistant reply
        elif k % 60 == 2:
            msgs.append({"role": "user", "content": "Thanks!"})  # ends with the user
        elif k % 60 == 3:
            msgs[2]["content"] = ""  # empty reply
        elif k % 60 == 4:
            msgs[1]["role"] = "human"  # wrong role name
        rows.append({"messages": msgs})
    rows += rows[10:16]  # duplicated conversations
    with open(out / "chat_finetune.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def noisy_flowers(rng: np.random.Generator) -> pd.DataFrame:
    """The clean flowers table with 8 labels deliberately flipped."""
    df = clean_flowers(rng)
    wrong = {"setosa": "virginica", "versicolor": "setosa", "virginica": "setosa"}
    for i in rng.choice(len(df), 8, replace=False):
        df.loc[i, "species"] = wrong[df.loc[i, "species"]]
    return df


def generate(out: str | Path = "datasentry-demo", *, quiet: bool = False) -> Path:
    """Write every sample dataset to ``out`` and return its path."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    clean_flowers(rng).to_csv(out / "flowers.csv", index=False)
    customers = messy_customers(rng)
    customers.to_csv(out / "customers.csv", index=False)
    customers.to_excel(out / "customers.xlsx", index=False)
    customers_v2(rng, customers).to_csv(out / "customers_v2.csv", index=False)
    leaky_loans(rng, out)
    imbalanced_fraud(rng).to_csv(out / "transactions.csv", index=False)
    try:
        imbalanced_fraud(rng).to_parquet(out / "transactions.parquet", index=False)
    except ImportError:
        print("pyarrow not installed; skipping transactions.parquet")
    image_dataset(rng, out)
    support_tickets(rng).to_csv(out / "support_tickets.csv", index=False)
    chat_finetune(rng, out)
    noisy_flowers(rng).to_csv(out / "flowers_noisy.csv", index=False)
    app_logs(rng).to_csv(out / "app_logs.csv", index=False)
    if not quiet:
        print(f"Sample datasets written to {out.resolve()}")
        for p in sorted(out.iterdir()):
            print("  ", p.name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("datasentry-demo"))
    generate(parser.parse_args().out)


if __name__ == "__main__":
    main()
