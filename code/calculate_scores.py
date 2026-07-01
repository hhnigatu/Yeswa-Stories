"""
calculate_scores.py
--------------------
Calculates BLEU and chrF scores for NLLB and Google Translate
across all 6 translation direction sheets.

Column structure (same for all sheets):
  B = Human Translation  (reference)
  C = source_sentence
  D = <target>_nllb      (hypothesis 1)
  E = <target>_google    (hypothesis 2)

Usage:
  pip install sacrebleu openpyxl pandas
  python calculate_scores.py
"""

import pandas as pd
import sacrebleu

# ---------------------------------------------------------------
# UPDATE THIS: path to your Excel file
# ---------------------------------------------------------------
EXCEL_FILE = "combined.xlsx"

# ---------------------------------------------------------------
# Your 6 sheet names — update if they differ
# ---------------------------------------------------------------
SHEETS = [
    "oromo_to_amharic",
    "oromo_to_tigrigna",
    "amharic_to_oromo",
    "amharic_to_tigrigna",
    "tigrigna_to_amharic",
    "tigrigna_to_oromo",
]

# Column names (same across all sheets)
REF_COL    = "Human Amharic Translation"  # column B — reference
NLLB_COL   = "amharic_nllb"               # column D — NLLB hypothesis
GOOGLE_COL = "amharic_google"             # column E — Google hypothesis


SHEET_COLS = {
    "oromo_to_amharic":    {"ref": "Human Amharic Translation",  "nllb": "amharic_nllb",  "google": "amharic_google"},
    "oromo_to_tigrigna":   {"ref": "Human Tigrigna Translation", "nllb": "tigrigna_nllb", "google": "tigrigna_google"},
    "amharic_to_oromo":    {"ref": "Human Oromo Translation",    "nllb": "oromo_nllb",    "google": "oromo_google"},
    "amharic_to_tigrigna": {"ref": "Human Tigrigna Translation", "nllb": "tigrigna_nllb", "google": "tigrigna_google"},
    "tigrigna_to_amharic": {"ref": "Human Amharic Translation",  "nllb": "amharic_nllb",  "google": "amharic_google"},
    "tigrigna_to_oromo":   {"ref": "Human Oromo Translation",    "nllb": "oromo_nllb",    "google": "oromo_google"},
}


def compute_scores(hypotheses: list, references: list) -> dict:
    """Return BLEU and chrF scores for a hypothesis list vs. a reference list."""
    refs_wrapped = [references]   # sacrebleu expects list-of-lists
    bleu = sacrebleu.corpus_bleu(hypotheses, refs_wrapped)
    chrf = sacrebleu.corpus_chrf(hypotheses, refs_wrapped)
    return {"bleu": round(bleu.score, 2), "chrf": round(chrf.score, 2)}


def main():
    xl = pd.ExcelFile(EXCEL_FILE)
    results = []

    for sheet in SHEETS:
        if sheet not in xl.sheet_names:
            print(f"WARNING: sheet '{sheet}' not found — skipping.")
            continue

        cols = SHEET_COLS[sheet]
        df   = xl.parse(sheet)

        # Drop rows missing reference, nllb, or google
        df = df.dropna(subset=[cols["ref"], cols["nllb"], cols["google"]])
        df = df.astype(str)   # ensure all text

        refs   = df[cols["ref"]].tolist()
        nllb   = df[cols["nllb"]].tolist()
        google = df[cols["google"]].tolist()

        nllb_scores   = compute_scores(nllb,   refs)
        google_scores = compute_scores(google, refs)

        results.append({
            "direction":     sheet,
            "n_sentences":   len(refs),
            "nllb_bleu":     nllb_scores["bleu"],
            "nllb_chrf":     nllb_scores["chrf"],
            "google_bleu":   google_scores["bleu"],
            "google_chrf":   google_scores["chrf"],
        })

        print(f"\n{'='*50}")
        print(f"  {sheet}  ({len(refs)} sentences)")
        print(f"{'='*50}")
        print(f"  {'Model':<14} {'BLEU':>8} {'chrF':>8}")
        print(f"  {'-'*32}")
        print(f"  {'NLLB':<14} {nllb_scores['bleu']:>8} {nllb_scores['chrf']:>8}")
        print(f"  {'Google':<14} {google_scores['bleu']:>8} {google_scores['chrf']:>8}")

    # ---------------------------------------------------------------
    # Save results to a tidy CSV you can paste into your paper
    # ---------------------------------------------------------------
    results_df = pd.DataFrame(results)
    output_csv = "mt_scores.csv"
    results_df.to_csv(output_csv, index=False)
    print(f"\n\nAll scores saved to: {output_csv}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()