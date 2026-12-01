"""
CivicBook Component 4 - build the multi-topic complaint dataset  (VERSION 6)

Changes from version 5 (2026-11-30):
  Q. 5-FOLD CROSS-VALIDATION (default, --mode cv). The REAL complaints of every department
     are put into 5 folds (by a hash of the text, stratified per department). For fold k:
     test = fold k (20%), validation = 10% of all complaints taken from the other folds,
     train = the rest (70%). Records are then built inside each split exactly as before,
     so no real complaint is ever in two splits of the same fold. Every complaint is in
     the test set of exactly one fold, so the 5 test sets together cover all complaints.
     Translations are only used when their original is in train/validation of that fold.
  R. SAME-ISSUE RECORDS ("do not split here" examples). Real single-issue complaints with
     two or more sentences are added as ONE sub-complaint, either as written (full stops)
     or with the full stops between the sentences turned into commas. They teach the model
     that a full stop or comma is not always a new issue. Real text only, no generated text.
     Two training variants are written with IDENTICAL validation and test files:
         with_neg/  train includes the same-issue records
         no_neg/    train without them (the v5 recipe) - for the before/after comparison
     Validation and test always contain them, so both variants are scored on the same records.
  S. --mode holdout builds ONE split like v5 (v4 split lock, 80/10/10) with the same-issue
     records, for training the final model that goes into the demo.

Run:
    python build_dataset_v6.py                 # 5 folds   -> dataset_v6/with_neg|no_neg/fold_0..4/
    python build_dataset_v6.py --mode holdout  # one split -> dataset_v6/with_neg|no_neg/holdout/

CivicBook Component 4 - build the multi-topic complaint dataset  (VERSION 5)

Changes from version 4 (2026-11-22):
  N. LECO departments come from leco_final_relabelled.xlsx (output of relabel_leco.py:
     written labelling rules + hand review), not from LECO's original categories.
     The script stops if a category is not one of the 4 LECO departments.
  O. SPLIT LOCK: every complaint keeps the train / validation / test split it had in v4
     (read from dataset_v4/source_split.xlsx, matched on the complaint text). Without this,
     moving complaints between departments would reshuffle the hash split, change which
     complaints are in the test set and push translated complaints into test.
     Complaints not found in v4 get the normal per-department hash split. If the v4 file
     is missing, everything uses the hash split (with a warning).
  P. dataset_stats.txt gets a "Relabelling" section: LECO counts per department and split,
     how many complaints changed department compared with v4, and how the split lock went.

Changes from version 3 (decided after the v3 results, 2026-10-21):
  K. Two issues are ALWAYS separated by a connector word, a comma or a full stop.
     Joins with nothing between them are not generated (ALLOW_NO_PUNCTUATION_JOINS = False).
  L. No complaints with two issues of the same department (MERGED_SAME_DEPT_SHARE = 0).
  M. Short-clause records can also use a full stop between clauses ("... ආවේ නෑ. පාර කැඩිලා").

Changes from version 2 - to match how citizens really type several issues:
  E. CLAUSE-STYLE records: half of the multi-topic records are built from SHORT issue
     clauses (3-15 words) written as ONE sentence, e.g.
        "වෝල්ටේජ් එක අඩුයි සහ මේ මාසේ බිල ආවේ නෑ"
        "bill not received and drain near temple road is blocked"
     The clause is the whole complaint if it is short, otherwise its first sentence.
  F. More connectors inside a sentence: සහ, හා, තව, අනිත් එක, and, plus, also, saha ...
     plus joins with only a comma or nothing at all (topic change only).
  G. Noise: some sub-complaints get a typo, a missing Sinhala vowel sign, or no capitals.
  H. Mixed-language complaints: for translated complaints with 2+ sentences, some
     sentences are swapped into the translation (code-mixing inside one issue).
  I. Two issues of the SAME department are NOT split. v3.1: this is done AFTER prediction
     (neighbouring parts with the same institution + department are merged), so no training
     records of this kind are made by default (MERGED_SAME_DEPT_SHARE = 0).
     ALLOW_NO_PUNCTUATION_JOINS switches joins with nothing between two issues on/off.
  J. Every record stores its style (full / clause) and the join type at each boundary
     (connector / comma / stop / none), so results can be reported per join type.

Changes from version 1 (build_dataset.py), kept from version 2:
  A. Language confound: reviewed NLLB translations (translations.xlsx) are added -
     English LECO complaints in Sinhala and Sinhala MC complaints in English.
     A translation always stays in the SAME split as its original, and only
     train / validation complaints are ever translated (the script checks this).
  B. Joins without connector words now also use a comma only ("... එනවා, light ...")
     or nothing at all, not only a full stop. Sinhala connector words can follow a
     comma too.
  C. Hand-written test set (handwritten_test.xlsx, optional): complaints written by
     the team, never used for training - the honest test of the language confound.
  D. Each split has its own random generator, so adding training data later does
     not change the validation or test records.

Reads (same folder):
    leco_final_relabelled.xlsx    columns: Description, Category (4 LECO departments) - v5
    dataset_v4/source_split.xlsx  optional - the v4 split of every complaint (split lock) - v5
    mc_engineering.xlsx   one complaint column             (MC Engineering)
    mc_health.xlsx        one complaint column             (MC Health)
    translations.xlsx     optional - output of translate_nllb.ipynb, after your review
    handwritten_test.xlsx optional - from handwritten_test_template.xlsx

Writes (folder "dataset_v5"):
    train.jsonl, validation.jsonl, test.jsonl   one record per line - for training
    handwritten_test.jsonl                      only if handwritten_test.xlsx exists
    dataset_view.xlsx                           the same records as readable sheets
    source_split.xlsx                           which complaint went to which split
    dataset_stats.txt                           counts for the methodology section

How it works
  1. Every real complaint is split 80/10/10 into train / validation / test,
     separately per department (stratified). This is done FIRST, so a real
     complaint used in a test record never appears in a train record (no leakage).
  2. Inside each split, records are built only from that split's complaints:
        single     one real complaint                      (1 sub-complaint)
        two_same   2 departments of the same institution   (2 sub-complaints)
        two_cross  1 LECO department + 1 MC department     (2 sub-complaints)
        three      3 different departments                 (3 sub-complaints)
     Sub-complaints are joined with Sinhala / English / Singlish connectors,
     or with only a full stop (so the model cannot rely on connector words).
     Some connectors are TEST-ONLY: they never appear in train or validation,
     so test results on them show whether the model generalises to connector
     words it has never seen (records are marked "unseen_connector": true).
  3. Tokens and BIO tags are produced: first token of each sub-complaint = B,
     the rest = I, connector tokens = O.
  4. Every record is checked (tokens, tags, spans, labels, leakage). The script
     stops with an error if any check fails.

Run:
    pip install pandas openpyxl
    python build_dataset_v5.py
"""

import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

# =============================================================== settings
SEED = 42

LECO_FILE = Path("leco_final_relabelled.xlsx")      # v5: relabelled LECO complaints
LECO_TEXT_COL = "Description"
LECO_LABEL_COL = "Category"
LECO_DEPARTMENTS = {"Account Issue", "Bill Issue", "General Query", "LECO Service Issue"}
MC_FILES = {                       # department name -> file (first column = complaint)
    "Engineering": Path("mc_engineering.xlsx"),
    "Health": Path("mc_health.xlsx"),
}
OUT_ROOT = Path("dataset_v6")
OUT_DIR = OUT_ROOT                  # set per fold / variant in main()
PREVIOUS_SPLIT_FILE = Path("dataset_v4/source_split.xlsx")   # v5 split lock (optional)
LOCK_SPLIT_TO_PREVIOUS = True      # False = plain per-department hash split, as in v4
TRANSLATIONS_FILE = Path("translations.xlsx")        # optional
HANDWRITTEN_FILE = Path("handwritten_test.xlsx")     # optional

SPLIT_RATIO = {"train": 0.8, "validation": 0.1, "test": 0.1}       # holdout mode (as v5)
CV_SPLIT_RATIO = {"train": 0.7, "validation": 0.1, "test": 0.2}    # cv mode: test = one fold of 5
N_FOLDS = 5

# v6: same-issue records (one real multi-sentence complaint = ONE sub-complaint) per split
SAME_ISSUE_COUNTS = {"train": 1000, "validation": 120, "test": 150}
SAME_ISSUE_JOINS = {"stop": 0.4, "comma": 0.6}   # keep the full stops / turn them into commas

# Single-topic records: at most this many real complaints per department
# (before the split) - stops LECO's 3,000+ bill complaints swamping MC.
# None = use every complaint.
SINGLE_CAP_PER_DEPARTMENT = 500

# Multi-topic records to build per split.
MULTI_COUNTS = {
    "train":      {"two_same": 2000, "two_cross": 2000, "three": 1500},
    "validation": {"two_same": 250,  "two_cross": 250,  "three": 190},
    "test":       {"two_same": 250,  "two_cross": 250,  "three": 190},
}

# Length limits (words). XLM-R reads at most 512 sub-word pieces, and a Sinhala
# word is often 2-3 pieces, so whole records are kept under ~150 words.
MAX_SEGMENT_WORDS = 60      # a complaint longer than this is used only as a single
MAX_TOTAL_WORDS = 150       # no record (single or multi) longer than this

# Share of joins that use no connector word, only punctuation (or nothing).
NO_WORD_CONNECTOR_SHARE = 0.25
# How those joins look: full stop / comma only / nothing at all
NO_WORD_STYLES = {"stop": 0.4, "comma": 0.4, "none": 0.2}
# Sinhala / Singlish connector words: share that follow a comma instead of a full stop
SI_COMMA_LEAD_SHARE = 0.3

# ---- v3: realistic multi-issue complaints
CLAUSE_STYLE_SHARE = 0.5          # multi-topic records built from short clauses in ONE sentence
CLAUSE_MIN_WORDS, CLAUSE_MAX_WORDS = 3, 15
CLAUSE_JOINS = {"connector": 0.45, "comma_connector": 0.15, "comma": 0.25, "stop": 0.15, "none": 0.0}
CLAUSE_END_STOP_SHARE = 0.5       # clause-style record ends with a full stop
NOISE_SHARE = 0.25                # sub-complaints with a typo / missing vowel sign / no capitals
MIXED_SHARE = 0.3                 # translated multi-sentence complaints turned into mixed language
MERGED_SAME_DEPT_SHARE = 0.0      # v3.1: 0 = no "two same-department issues as one part" records.
                                  # The rule "same department -> one sub-complaint" is applied after
                                  # prediction instead (neighbouring parts with the same institution
                                  # and department are merged). Set 0.1 to bring them back.
ALLOW_NO_PUNCTUATION_JOINS = False  # v4: never join two issues with nothing between them
                                  # (only a connector word, a comma or a full stop)
GREETINGS = ("dear", "sir", "madam", "hi ", "hello", "good morning", "good afternoon",
             "good evening", "ආයුබෝවන්", "මහත්මයාණෙනි", "මහත්මිය", "ගරු ")
# ======================================================================

INSTITUTION = {"LECO": "LECO", "MC": "MC"}
SINHALA_RE = re.compile(r"[඀-෿]")
SENTENCE_END = (".", "!", "?", "।", "෴")

# ---------------------------------------------------------------- connectors
# Each connector is the text placed BETWEEN two sub-complaints. All its tokens are O.
CONNECTORS = {
    "si": ["ඒ වගේම", "ඒ වාගේම", "එමෙන්ම", "තවද", "ඊට අමතරව", "ඒ හැර",
           "ඒත් එක්කම", "තවත් දෙයක් තමයි", "අනෙක් කාරණය නම්",
           "තව ප්‍රශ්නයක් තියෙනවා.", "තවත් ගැටලුවක් තියෙනවා."],
    "en": ["Also", "And also", "In addition", "Furthermore", "Moreover",
           "Apart from that", "Besides that", "As well as that",
           "Another issue:", "There is another problem too."],
    "singlish": ["ewagema", "e wagema", "thawa", "ita amatharawa", "anith eka",
                 "thawa prashnayak thiyenawa.", "e witharak nemei"],
}
EN_LOWER_AFTER_COMMA = ["and", "and also", "also", "as well as that"]

# TEST-ONLY connectors: used only when building test records, never in train or
# validation. Keep them different from every connector above (the script checks).
TEST_ONLY_CONNECTORS = {
    "si": ["ඒ අතරම", "මීට අමතරව", "එසේම", "ඒ අතරේ", "තවත් කරුණක් තමයි",
           "තවත් පැමිණිල්ලක් තියෙනවා."],
    "en": ["On top of that", "Additionally", "What is more", "Along with that",
           "One more problem:", "I also have another complaint."],
    "singlish": ["mee athare", "ekka thawa", "thawa ekak", "thawa deyak thiyenawa."],
}
# In test records, this share of connector joins uses a test-only connector.
TEST_ONLY_SHARE = 0.5

# v3: connectors used INSIDE one sentence (clause-style records), all tokens O
CLAUSE_CONNECTORS = {
    "si": ["සහ", "හා", "තව", "ඒ වගේම", "අනිත් එක", "අනිත් එක තමයි", "අනෙක් එක",
           "තව දෙයක්", "ඒ එක්කම", "ඊට අමතරව"],
    "en": ["and", "and also", "also", "plus", "another thing", "another issue is", "as well as"],
    "singlish": ["saha", "ha", "thawa", "anith eka", "ewagema", "anika"],
}
TEST_ONLY_CLAUSE_CONNECTORS = {
    "si": ["ඊළඟට", "ඒ විතරක් නෙවෙයි", "මීට අමතරව"],
    "en": ["besides", "on top of that", "and then"],
    "singlish": ["eekath ekka", "ilaga eka"],
}


def all_connector_words(test_only):
    lists = [TEST_ONLY_CONNECTORS, TEST_ONLY_CLAUSE_CONNECTORS] if test_only else \
            [CONNECTORS, CLAUSE_CONNECTORS, {"en": EN_LOWER_AFTER_COMMA}]
    return {w.lower().strip(",.;:!? ") for d in lists for ws in d.values() for w in ws}


# ---------------------------------------------------------------- tokeniser
# Splits on whitespace, then separates punctuation at the start/end of a word.
# Sinhala letters, vowel signs and zero-width joiners stay inside the word.
# <NUMBER> / <EMAIL> stay whole. The same function is used everywhere.
PEEL = set(".,!?;:\"'()[]{}…“”‘’|෴")


def tokenize(text: str):
    tokens = []
    for chunk in text.split():
        lead, trail = [], []
        while chunk and chunk[0] in PEEL:
            lead.append(chunk[0])
            chunk = chunk[1:]
        while chunk and chunk[-1] in PEEL:
            trail.insert(0, chunk[-1])
            chunk = chunk[:-1]
        tokens.extend(lead)
        if chunk:
            tokens.append(chunk)
        tokens.extend(trail)
    return tokens


def clean(text) -> str:
    """NFC-normalise and collapse whitespace (line breaks become spaces)."""
    text = unicodedata.normalize("NFC", "" if pd.isna(text) else str(text))
    return " ".join(text.split())


def compare_key(text: str) -> str:
    """Sinhala-aware key used only to detect the same complaint twice.
    v5: the Excel line-break code _x000D_ is ignored, so a complaint matches whether or not
    a tool (e.g. relabel_leco.py) has already removed it."""
    text = re.sub(r"_x000[dD]_", " ", text)
    text = "".join(ch for ch in text if ch not in "​‌‍﻿").lower()
    return "".join(ch for ch in text
                   if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def language(text: str) -> str:
    return "si" if SINHALA_RE.search(text) else "en"


# ---------------------------------------------------------------- load sources
def load_sources():
    rows = []
    leco = pd.read_excel(LECO_FILE)
    for c in (LECO_TEXT_COL, LECO_LABEL_COL):
        if c not in leco.columns:
            sys.exit(f"{LECO_FILE}: column '{c}' not found. Columns: {list(leco.columns)}")
    cats = leco[LECO_LABEL_COL].map(clean)
    bad = sorted(set(cats[leco[LECO_TEXT_COL].notna()]) - LECO_DEPARTMENTS)
    if bad:
        sys.exit(f"{LECO_FILE}: unknown LECO categories {bad}. Allowed: {sorted(LECO_DEPARTMENTS)}. "
                 "Fix them in relabel_leco.py / the hand review and run it again.")
    for i, (t, d) in enumerate(zip(leco[LECO_TEXT_COL], leco[LECO_LABEL_COL])):
        rows.append({"source_id": f"LECO-{i + 2}", "institution": "LECO",
                     "department": clean(d), "text": clean(t)})
    for dept, path in MC_FILES.items():
        mc = pd.read_excel(path)
        col = mc.columns[0]
        for i, t in enumerate(mc[col]):
            rows.append({"source_id": f"MC-{dept[:3].upper()}-{i + 2}", "institution": "MC",
                         "department": dept, "text": clean(t)})

    src = pd.DataFrame(rows)
    src["translated"] = False
    src["mixed"] = False
    src["original_source_id"] = ""
    src["n_words"] = src["text"].apply(lambda t: len(tokenize(t)))
    src["key"] = src["text"].apply(compare_key)
    src["language"] = src["text"].apply(language)

    dropped = {}
    empty = (src["key"] == "") | (src["department"] == "")
    dropped["empty text or department"] = int(empty.sum())
    src = src[~empty]
    dup = src.duplicated("key", keep="first")       # same complaint in two files/departments
    dropped["duplicate across files"] = int(dup.sum())
    src = src[~dup]
    return src.reset_index(drop=True), dropped


# ---------------------------------------------------------------- split
def stable_order(key: str) -> str:
    return hashlib.md5(f"{SEED}|{key}".encode("utf-8")).hexdigest()


def load_previous_split():
    """v5: {compare_key: (split, institution, department)} of the REAL complaints in v4."""
    info = {"file": str(PREVIOUS_SPLIT_FILE)}
    if not LOCK_SPLIT_TO_PREVIOUS:
        info["status"] = "switched off - hash split for every complaint"
        return {}, info
    if not PREVIOUS_SPLIT_FILE.exists():
        info["status"] = "NOT FOUND - hash split for every complaint (test set will differ from v4)"
        print(f"\nWARNING: {PREVIOUS_SPLIT_FILE} not found. Copy the v4 output folder next to this "
              "script to keep the v4 train/validation/test split.")
        return {}, info
    prev = pd.read_excel(PREVIOUS_SPLIT_FILE)
    need = {"text", "split", "institution", "department"}
    if need - set(prev.columns):
        sys.exit(f"{PREVIOUS_SPLIT_FILE}: missing columns {need - set(prev.columns)}")
    if "translated" in prev.columns:
        prev = prev[~prev["translated"].astype(bool)]
    prev = prev[prev["split"].isin(list(SPLIT_RATIO))]
    out = {}
    for t, sp, inst, dept in zip(prev["text"], prev["split"], prev["institution"], prev["department"]):
        out.setdefault(compare_key(clean(t)), (sp, inst, clean(dept)))
    info["status"] = "used"
    info["real complaints in the v4 file"] = len(out)
    return out, info


def split_sources(src, previous=None):
    """v5: a complaint found in the v4 split keeps that split (split lock). The others are
    split as below, per department, so the 80/10/10 ratio holds for new complaints.

    v2: inside each department, complaints are ordered by a hash of their text and
    cut 10% test / 10% validation / 80% train. A complaint keeps its split even when
    other complaints are added, removed or relabelled (e.g. after LECO's answer), so
    translations made earlier stay valid and the test set stays stable."""
    src = src.copy()
    previous = previous or {}
    src["split"] = src["key"].map(lambda k: previous[k][0] if k in previous else "")
    src["split_locked"] = src["split"] != ""
    src["v4_department"] = src["key"].map(lambda k: previous[k][2] if k in previous else "")
    free = src[~src["split_locked"]]
    for _, idx in free.groupby(["institution", "department"]).groups.items():
        idx = sorted(idx, key=lambda i: stable_order(src.at[i, "key"]))
        n = len(idx)
        n_test = max(1, round(n * SPLIT_RATIO["test"]))
        n_val = max(1, round(n * SPLIT_RATIO["validation"]))
        src.loc[idx[:n_test], "split"] = "test"
        src.loc[idx[n_test:n_test + n_val], "split"] = "validation"
        src.loc[idx[n_test + n_val:], "split"] = "train"
    return src


def assign_folds(src, k_folds=N_FOLDS):
    """v6: per department, complaints ordered by a hash of their text and dealt into k folds
    in turn (stratified: every fold gets ~1/k of every department)."""
    src = src.copy()
    src["fold"] = -1
    for _, idx in src.groupby(["institution", "department"]).groups.items():
        idx = sorted(idx, key=lambda i: stable_order(src.at[i, "key"]))
        for pos, i in enumerate(idx):
            src.at[i, "fold"] = pos % k_folds
    return src


def split_for_fold(src, fold):
    """v6: test = this fold; validation = 10% of the department's complaints, taken from the
    other folds (second hash order); train = the rest."""
    src = src.copy()
    src["split"] = "train"
    src.loc[src["fold"] == fold, "split"] = "test"
    src["split_locked"] = False
    src["v4_department"] = ""
    for _, idx in src.groupby(["institution", "department"]).groups.items():
        n_total = len(idx)
        rest = [i for i in idx if src.at[i, "fold"] != fold]
        rest = sorted(rest, key=lambda i: hashlib.md5(f"{SEED}|val|{src.at[i, 'key']}".encode()).hexdigest())
        n_val = max(1, round(n_total * CV_SPLIT_RATIO["validation"]))
        src.loc[rest[:n_val], "split"] = "validation"
    return src


# ---------------------------------------------------------------- translations (v2)
REVIEW_OK = {"good", "understandable"}


def add_translations(src):
    """Adds reviewed translations as extra source rows in the SAME split as the original.
    A row is used if review != Wrong and (no automatic flag, or review is Good/Understandable)."""
    info = {"file": "not found - no translations added"}
    if not TRANSLATIONS_FILE.exists():
        return src, info
    tr = pd.read_excel(TRANSLATIONS_FILE, sheet_name="translations").fillna("")
    need = {"source_id", "translated_text", "auto_flag", "review", "target_language"}
    if need - set(tr.columns):
        sys.exit(f"{TRANSLATIONS_FILE}: missing columns {need - set(tr.columns)}")

    review = tr["review"].astype(str).str.strip().str.lower()
    flagged = tr["auto_flag"].astype(str).str.strip() != ""
    wrong = review == "wrong"
    keep = ~wrong & (~flagged | review.isin(REVIEW_OK))
    reviewed = review[review.isin(REVIEW_OK | {"wrong"})]
    info = {"file": str(TRANSLATIONS_FILE), "rows in file": len(tr),
            "removed - marked Wrong": int(wrong.sum()),
            "removed - automatic flag, not reviewed OK": int((flagged & ~wrong & ~review.isin(REVIEW_OK)).sum()),
            "reviewed": len(reviewed),
            "review results": dict(Counter(reviewed.str.capitalize()))}
    tr = tr[keep]

    if "original_text" not in tr.columns:
        sys.exit(f"{TRANSLATIONS_FILE}: column 'original_text' is needed")
    # match on the complaint TEXT, not the row number, so the file still works after
    # the LECO/MC files are corrected (rows removed, labels changed)
    by_key = {r["key"]: r for r in src.to_dict("records")}
    rows, skipped = [], Counter()
    for t in tr.itertuples():
        orig = by_key.get(compare_key(clean(t.original_text)))
        if orig is None:
            skipped["original no longer in the source files"] += 1
            continue
        sid = orig["source_id"]
        if orig["split"] not in ("train", "validation"):     # never translate test complaints
            skipped["original is now in the test split"] += 1
            continue
        text = clean(t.translated_text)
        lang = language(text)
        if lang != t.target_language or lang == orig["language"]:
            skipped["translation is in the wrong language"] += 1
            continue
        rows.append({"source_id": f"{sid}-T", "institution": orig["institution"],
                     "department": orig["department"], "text": text, "translated": True,
                     "original_source_id": sid, "n_words": len(tokenize(text)),
                     "key": compare_key(text), "language": lang, "split": orig["split"]})
    for reason, n in skipped.items():
        info[f"removed - {reason}"] = n
    if skipped["original no longer in the source files"] > 0.2 * max(len(tr), 1):
        print(f"\nWARNING: {skipped['original no longer in the source files']} of {len(tr)} translations could not be matched "
              "to the current source files. If the LECO/MC files changed, run the translation "
              "notebook again on the new source_split.xlsx.")

    add = pd.DataFrame(rows)
    if add.empty:
        return src, info
    dup = add["key"].isin(set(src["key"])) | add.duplicated("key") | (add["key"] == "")
    info["removed - same text as another complaint"] = int(dup.sum())
    add = add[~dup]
    info["added"] = len(add)
    return pd.concat([src, add], ignore_index=True), info


# ---------------------------------------------------------------- v3: clauses, noise, mixing
SENT_RE = re.compile(r"(?<=[.!?\u0DF4\u0964])\s+")
SI_VOWEL_SIGNS = {chr(c) for c in range(0x0DCF, 0x0DE0)} | {"\u0DF2", "\u0DF3", "\u200d"}


def drop_greeting(text):
    """'Dear sir, my bill is wrong' -> 'my bill is wrong'."""
    if text.lower().startswith(GREETINGS) and "," in text[:40]:
        return text.split(",", 1)[1].strip()
    return text


def short_clause(text):
    """A short issue clause: the first sentence of the complaint, else the whole complaint,
    else the first comma clause. Greetings and final punctuation removed.
    None if nothing of 3-15 words is found."""
    text = drop_greeting(text)
    first_sentence = drop_greeting(SENT_RE.split(text)[0])
    for cand in (first_sentence, text, first_sentence.split(",")[0]):
        c = cand.strip().rstrip("".join(SENTENCE_END) + ",;: ").strip()
        if not c or c.lower().startswith(GREETINGS):
            continue
        if CLAUSE_MIN_WORDS <= len(tokenize(c)) <= CLAUSE_MAX_WORDS:
            return c
    return None


def lower_keep_placeholders(text):
    return text.lower().replace("<number>", "<NUMBER>").replace("<email>", "<EMAIL>")


def add_noise(text, rng):
    """1-2 small typing errors: a missing Sinhala vowel sign / joiner, or a dropped or swapped
    English letter. English text may also lose its capitals. Placeholders are never touched."""
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 4 and "<" not in w]
    for _ in range(rng.randint(1, 2) if idx else 0):
        i = rng.choice(idx)
        w = words[i]
        if SINHALA_RE.search(w):
            signs = [k for k, ch in enumerate(w) if ch in SI_VOWEL_SIGNS]
            if signs:
                k = rng.choice(signs)
                w = w[:k] + w[k + 1:]
        else:
            k = rng.randrange(1, len(w) - 1)
            w = w[:k] + w[k + 1:] if rng.random() < 0.5 else w[:k] + w[k + 1] + w[k] + w[k + 2:]
        if w:
            words[i] = w
    text = " ".join(words)
    if not SINHALA_RE.search(text) and rng.random() < 0.5:
        text = lower_keep_placeholders(text)
    return text


def add_mixed(src):
    """Mixed-language versions of translated complaints: some sentences stay in the original
    language, the others come from the translation. Same split and label as the original."""
    rng = random.Random(f"{SEED}-mixed")
    by_id = src.set_index("source_id")
    rows = []
    for t in src[src.translated].itertuples():
        if rng.random() >= MIXED_SHARE or t.original_source_id not in by_id.index:
            continue
        a = SENT_RE.split(by_id.loc[t.original_source_id, "text"])
        b = SENT_RE.split(t.text)
        if len(a) < 2 or len(a) != len(b):
            continue
        switch = set(rng.sample(range(len(a)), rng.randrange(1, len(a))))
        text = " ".join(b[i] if i in switch else a[i] for i in range(len(a)))
        rows.append({"source_id": f"{t.original_source_id}-M", "institution": t.institution,
                     "department": t.department, "text": text, "translated": True, "mixed": True,
                     "original_source_id": t.original_source_id, "n_words": len(tokenize(text)),
                     "key": compare_key(text), "language": language(text), "split": t.split})
    add = pd.DataFrame(rows)
    if add.empty:
        return src, 0
    add = add[~add["key"].isin(set(src["key"])) & ~add.duplicated("key")]
    return pd.concat([src, add], ignore_index=True), len(add)


def pick_language(a, b, rng):
    if a == b == "si":
        return rng.choices(["si", "singlish"], [0.75, 0.25])[0]
    if a == b == "en":
        return rng.choices(["en", "singlish"], [0.85, 0.15])[0]
    return rng.choice(["si", "en", "singlish"])


def make_clause_connector(prev_text, next_text, rng, split):
    """v3: join INSIDE one sentence. Same return format as make_connector."""
    joins = {k: v for k, v in CLAUSE_JOINS.items() if ALLOW_NO_PUNCTUATION_JOINS or k != "none"}
    style = rng.choices(list(joins), list(joins.values()))[0]
    if style == "comma":
        return ",", True, "", False, False
    if style == "stop":
        return ".", True, "", False, False
    if style == "none":
        return "", False, "", False, False
    lang = pick_language(language(prev_text), language(next_text), rng)
    unseen = split == "test" and rng.random() < TEST_ONLY_SHARE
    word = rng.choice((TEST_ONLY_CLAUSE_CONNECTORS if unseen else CLAUSE_CONNECTORS)[lang])
    if style == "comma_connector":
        return f", {word}", True, word, unseen, False
    return word, False, word, unseen, False


def merge_same_department(a, b, rng):
    """Two issues of the SAME department written together -> ONE sub-complaint (not split).
    The connector inside is part of the sub-complaint (tagged I), never a test-only word."""
    first = a["text"].rstrip("".join(SENTENCE_END)).rstrip()
    lang = pick_language(language(a["text"]), language(b["text"]), rng)
    sep = rng.choice([f" {rng.choice(CLAUSE_CONNECTORS[lang])} ", ", ", " "])
    second = b["text"]
    if second[:1].isupper() and not second.startswith(("I ", "<")):
        second = second[0].lower() + second[1:]
    text = first + sep + second
    return {**a, "text": text, "source_id": f'{a["source_id"]}+{b["source_id"]}',
            "language": language(text), "n_words": len(tokenize(text)),
            "translated": bool(a.get("translated")) or bool(b.get("translated")),
            "mixed": bool(a.get("mixed")) or bool(b.get("mixed")),
            "noisy": bool(a.get("noisy")) or bool(b.get("noisy")), "merged": True}


def join_type(conn, word, prev_text):
    if word:
        return "connector"
    if conn.startswith(","):
        return "comma"
    if conn == "." or prev_text.endswith(SENTENCE_END):
        return "stop"
    return "none"


# ---------------------------------------------------------------- record building
def make_connector(prev_text, next_text, rng, split):
    """Returns (connector_text, glue, word, unseen, strip_prev).
    glue=True means no space before it; word = connector word used ('' if none);
    unseen = True if the word is a test-only connector;
    strip_prev = True means remove the full stop at the end of the previous part
    (used for comma-only joins: "... බිල වැඩියි, පාර කැඩිලා ...")."""
    ends_sentence = prev_text.endswith(SENTENCE_END)
    if rng.random() < NO_WORD_CONNECTOR_SHARE:
        styles = {k: v for k, v in NO_WORD_STYLES.items() if ALLOW_NO_PUNCTUATION_JOINS or k != "none"}
        style = rng.choices(list(styles), list(styles.values()))[0]
        if style == "comma":
            return ",", True, "", False, ends_sentence
        if style == "none" or ends_sentence:          # just a space between the parts
            return "", False, "", False, False
        return ".", True, "", False, False

    a, b = language(prev_text), language(next_text)
    if a == b == "si":
        lang = rng.choices(["si", "singlish"], [0.75, 0.25])[0]
    elif a == b == "en":
        lang = rng.choices(["en", "singlish"], [0.85, 0.15])[0]
    else:
        lang = rng.choice(["si", "en", "singlish"])

    unseen = split == "test" and rng.random() < TEST_ONLY_SHARE
    word = rng.choice((TEST_ONLY_CONNECTORS if unseen else CONNECTORS)[lang])
    sentence_like = word.endswith(".") or word.endswith(":")

    if ends_sentence:
        lead, glue = "", False
    elif sentence_like:
        lead, glue = ".", True
    elif lang != "en":                                 # "..., ඒ වගේම ..." as well as ". ඒ වගේම"
        lead, glue = (",", True) if rng.random() < SI_COMMA_LEAD_SHARE else (".", True)
    else:
        lead, glue = rng.choice([(".", True), (",", True)])

    lowered = False
    if lang == "en":
        if lead == "," and not sentence_like and not unseen:
            word = rng.choice(EN_LOWER_AFTER_COMMA)      # ", and ..."  ", also ..."
            lowered = True
        elif lead == "," and not sentence_like:          # test-only word after a comma
            word = word[0].lower() + word[1:]            # ", on top of that ..."
            lowered = True
        elif not sentence_like:
            word = word[0].upper() + word[1:]
    # optional comma after the connector word ("Also, ...", "ඒ වගේම, ...")
    trail = "" if sentence_like or lowered or rng.random() < 0.5 else ","
    text = f"{lead} {word}{trail}".strip() if lead else f"{word}{trail}"
    return text, glue, word, unseen, False


def fixed_connector(conn):
    """Connector typed by hand in the hand-written test set (may be empty)."""
    conn = clean(conn)
    glue = conn[:1] in {",", ".", ";", ":", "!", "?"}
    word = conn.strip(",.;:!? ")
    known = all_connector_words(test_only=False)
    unseen = bool(word) and word.lower() not in known      # never seen in training
    return conn, glue, word, unseen, False


def build_record(parts, rng, split, connectors=None, style="full"):
    """parts = list of source rows (dicts). Returns (raw, tokens, tags, subs, conn_info).
    connectors = hand-typed connector texts (hand-written test set); else random.
    style = "full" (whole complaints, v2 joins) or "clause" (short clauses, one sentence)."""
    pieces = []             # (text, is_sub_index or None, glue)
    words, unseen_any, joins = [], False, []
    for i, p in enumerate(parts):
        if i > 0:
            if connectors is not None:
                conn, glue, word, unseen, strip_prev = fixed_connector(connectors[i - 1])
            elif style == "clause":
                conn, glue, word, unseen, strip_prev = make_clause_connector(
                    parts[i - 1]["text"], p["text"], rng, split)
            else:
                conn, glue, word, unseen, strip_prev = make_connector(
                    parts[i - 1]["text"], p["text"], rng, split)
            if strip_prev:                              # "... වැඩියි." -> "... වැඩියි" before a comma
                text, sub_i, g = pieces[-1]
                stripped = text.rstrip("".join(SENTENCE_END)).rstrip()
                if stripped:
                    pieces[-1] = (stripped, sub_i, g)
            joins.append(join_type(conn, word, pieces[-1][0]))
            words.append(word)
            unseen_any = unseen_any or unseen
            if conn:
                pieces.append((conn, None, glue))
        pieces.append((p["text"], i, False))

    raw, tokens, tags = "", [], []
    subs = [None] * len(parts)
    for text, sub_i, glue in pieces:
        if raw and not glue:
            raw += " "
        start_char = len(raw)
        raw += text
        toks = tokenize(text)
        start_tok = len(tokens)
        tokens.extend(toks)
        if sub_i is None:
            tags.extend(["O"] * len(toks))
        else:
            tags.extend(["B"] + ["I"] * (len(toks) - 1))
            p = parts[sub_i]
            subs[sub_i] = {
                "text": text, "institution": p["institution"], "department": p["department"],
                "token_start": start_tok, "token_end": len(tokens),
                "char_start": start_char, "char_end": len(raw),
                "language": p["language"], "source_id": p["source_id"],
                "translated": bool(p.get("translated", False)),
                "mixed": bool(p.get("mixed", False)), "noisy": bool(p.get("noisy", False)),
                "merged": bool(p.get("merged", False)),
            }
    return raw, tokens, tags, subs, (words, unseen_any, joins)


# ---------------------------------------------------------------- generation
def generate(src):
    depts = sorted({(r.institution, r.department) for r in src.itertuples()})
    leco_depts = [d for d in depts if d[0] == "LECO"]
    mc_depts = [d for d in depts if d[0] == "MC"]
    combos = {
        "two_same_by_inst": {"LECO": list(combinations(leco_depts, 2)),
                             "MC": list(combinations(mc_depts, 2))},
        "two_cross": [(a, b) for a in leco_depts for b in mc_depts],
        "three": [c for c in combinations(depts, 3)
                  if len({d[0] for d in c}) >= 1],
    }

    records, seen_text = {}, set()
    usage = Counter()
    for split in SPLIT_RATIO:
        rng = random.Random(f"{SEED}-{split}")      # own generator per split
        part = src[src["split"] == split]
        pool = {d: part[(part.institution == d[0]) & (part.department == d[1])]
                .to_dict("records") for d in depts}
        full_pool = {d: [r for r in rows if r["n_words"] <= MAX_SEGMENT_WORDS]
                     for d, rows in pool.items()}
        clause_pool = {d: [r for r in rows if r["clause"]] for d, rows in pool.items()}
        out = []

        def prep(r, style):
            """Copy of a source row with the text used in this record (clause + noise)."""
            p = dict(r)
            if style == "clause":
                p["text"] = r["clause"]
            if rng.random() < NOISE_SHARE:
                p["text"], p["noisy"] = add_noise(p["text"], rng), True
            p["n_words"] = len(tokenize(p["text"]))
            return p

        # --- single-topic (whole complaints, some with noise)
        for d in depts:
            rows = [r for r in pool[d] if r["n_words"] <= MAX_TOTAL_WORDS]
            if SINGLE_CAP_PER_DEPARTMENT:
                cap = round(SINGLE_CAP_PER_DEPARTMENT * SPLIT_RATIO[split])
                rows = rng.sample(rows, min(cap, len(rows)))
            for r in rows:
                p = prep(r, "full")
                raw, toks, tags, subs, conn = build_record([p], rng, split)
                if raw in seen_text:                      # noise made it equal to another one
                    raw, toks, tags, subs, conn = build_record([dict(r)], rng, split)
                    if raw in seen_text:
                        continue
                seen_text.add(raw)
                usage[r["source_id"]] += 1
                out.append(("single", "full", raw, toks, tags, subs, conn))

        # --- multi-topic
        def pick(d, style, exclude=()):
            rows = [r for r in (clause_pool if style == "clause" else full_pool)[d]
                    if r["source_id"] not in exclude]
            if not rows:
                return None
            low = min(usage[r["source_id"]] for r in rows)
            return rng.choice([r for r in rows if usage[r["source_id"]] == low])

        for kind, n in MULTI_COUNTS[split].items():
            made, tries = 0, 0
            while made < n and tries < n * 50:
                tries += 1
                style = "clause" if rng.random() < CLAUSE_STYLE_SHARE else "full"
                if kind == "two_same":
                    inst = rng.choice([i for i, c in combos["two_same_by_inst"].items() if c])
                    combo = rng.choice(combos["two_same_by_inst"][inst])
                else:
                    combo = rng.choice(combos[kind])
                rows = [pick(d, style) for d in combo]
                if any(r is None for r in rows):
                    continue
                parts = [prep(r, style) for r in rows]
                used_ids = [r["source_id"] for r in rows]
                # two issues of the SAME department -> one sub-complaint (not split)
                if MERGED_SAME_DEPT_SHARE and rng.random() < MERGED_SAME_DEPT_SHARE:
                    j = rng.randrange(len(parts))
                    other = pick(combo[j], style, exclude=set(used_ids))
                    if other is not None:
                        parts[j] = merge_same_department(parts[j], prep(other, style), rng)
                        used_ids.append(other["source_id"])
                if sum(p["n_words"] for p in parts) > MAX_TOTAL_WORDS - 10:
                    continue
                rng.shuffle(parts)
                if style == "clause":
                    for k in range(1, len(parts)):          # one sentence: no capital after a join
                        t = parts[k]["text"]
                        if t[:1].isupper() and not t.startswith(("I ", "<")):
                            parts[k] = {**parts[k], "text": t[0].lower() + t[1:]}
                    if rng.random() < CLAUSE_END_STOP_SHARE:
                        parts[-1] = {**parts[-1], "text": parts[-1]["text"] + "."}
                raw, toks, tags, subs, conn = build_record(parts, rng, split, style=style)
                if raw in seen_text:
                    continue
                seen_text.add(raw)
                for sid in used_ids:
                    usage[sid] += 1
                out.append((kind, style, raw, toks, tags, subs, conn))
                made += 1
            if made < n:
                print(f"  WARNING {split}/{kind}: built {made} of {n}")

        # --- v6: same-issue records: one real complaint with 2+ sentences = ONE sub-complaint.
        # Built AFTER everything else with their own random generator, so the other records
        # are exactly the same with or without them.
        out_si = []
        si_rng = random.Random(f"{SEED}-{split}-same-issue")
        n_si = SAME_ISSUE_COUNTS.get(split, 0)
        cands = {d: [r for r in pool[d] if r["n_words"] <= MAX_TOTAL_WORDS and
                     len([x for x in SENT_RE.split(r["text"].strip()) if x.strip()]) >= 2]
                 for d in depts}
        si_depts = [d for d in depts if cands[d]]
        si_used = Counter()
        tries = 0
        while si_depts and len(out_si) < n_si and tries < n_si * 20:
            tries += 1
            d = si_depts[tries % len(si_depts)]                  # departments in turn
            low_use = min(si_used[r["source_id"]] for r in cands[d])
            r = si_rng.choice([x for x in cands[d] if si_used[x["source_id"]] == low_use])
            join = si_rng.choices(list(SAME_ISSUE_JOINS), list(SAME_ISSUE_JOINS.values()))[0]
            text = r["text"]
            if join == "stop" and build_record([dict(r)], si_rng, split)[0] in seen_text:
                join = "comma"            # as written it is already a single record -> comma version
            if join == "comma":
                sents = [x.strip() for x in SENT_RE.split(text.strip()) if x.strip()]
                pieces = []
                for k, x in enumerate(sents):
                    if k < len(sents) - 1:
                        x = x.rstrip("".join(SENTENCE_END)).rstrip()
                    if k > 0 and x[:1].isupper() and not x.startswith(("I ", "<")):
                        x = x[0].lower() + x[1:]
                    if x:
                        pieces.append(x)
                text = ", ".join(pieces)
            p = {**r, "text": text}
            if si_rng.random() < NOISE_SHARE:
                p["text"], p["noisy"] = add_noise(p["text"], si_rng), True
            p["n_words"] = len(tokenize(p["text"]))
            raw, toks, tags, subs, conn = build_record([p], si_rng, split)
            if raw in seen_text:
                continue
            seen_text.add(raw)
            si_used[r["source_id"]] += 1
            out_si.append((join, raw, toks, tags, subs, conn))
        if len(out_si) < n_si:
            print(f"  NOTE {split}/same_issue: built {len(out_si)} of {n_si}")

        rng.shuffle(out)
        prefix = {"train": "TR", "validation": "VA", "test": "TE"}[split]
        records[split] = []
        for i, (kind, style, raw, toks, tags, subs, (cwords, unseen, joins)) in enumerate(out, 1):
            records[split].append({
                "complaint_id": f"{prefix}-{i:06d}",
                "split": split,
                "complaint_type": kind,
                "style": style,
                "num_sub_complaints": len(subs),
                "raw_complaint_text": raw,
                "tokens": toks,
                "bio_tags": tags,
                "sub_complaints": subs,
                "target_institutions": [s["institution"] for s in subs],
                "target_departments": [s["department"] for s in subs],
                "connector_words": cwords,
                "join_types": joins,
                "unseen_connector": unseen,
                "has_translated_part": any(s["translated"] for s in subs),
                "has_mixed_part": any(s["mixed"] for s in subs),
                "has_merged_part": any(s["merged"] for s in subs),
                "noisy": any(s["noisy"] for s in subs),
                "language_swap": any(is_swap(s) for s in subs),
                "same_issue": False,
                "is_fake": False,
            })
        for i, (join, raw, toks, tags, subs, (cwords, unseen, joins)) in enumerate(out_si, 1):
            records[split].append({
                "complaint_id": f"{prefix}-S{i:05d}",
                "split": split,
                "complaint_type": "single",
                "style": "same_issue",
                "same_issue": True,
                "same_issue_join": join,
                "num_sub_complaints": 1,
                "raw_complaint_text": raw,
                "tokens": toks,
                "bio_tags": tags,
                "sub_complaints": subs,
                "target_institutions": [s["institution"] for s in subs],
                "target_departments": [s["department"] for s in subs],
                "connector_words": cwords,
                "join_types": joins,
                "unseen_connector": False,
                "has_translated_part": any(s["translated"] for s in subs),
                "has_mixed_part": any(s["mixed"] for s in subs),
                "has_merged_part": False,
                "noisy": any(s["noisy"] for s in subs),
                "language_swap": any(is_swap(s) for s in subs),
                "is_fake": False,
            })
    return records, usage


class _NoWriter:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def is_swap(sub):
    """LECO in Sinhala or MC in English - the case the language confound gets wrong."""
    return (sub["institution"], sub["language"]) in {("LECO", "si"), ("MC", "en")}


# ---------------------------------------------------------------- hand-written test set (v2)
def build_handwritten(src):
    """handwritten_test.xlsx: one complaint per row, written by the team (never trained on).
    Columns: part_1, department_1, connector_1, part_2, department_2, connector_2,
             part_3, department_3  (part_2 / part_3 may be empty)."""
    if not HANDWRITTEN_FILE.exists():
        return [], []
    hw = pd.read_excel(HANDWRITTEN_FILE).fillna("")
    dept_inst = dict(zip(src["department"], src["institution"]))
    records, rows, errors = [], [], []
    for n, r in enumerate(hw.to_dict("records"), start=2):          # Excel row number
        parts, conns = [], []
        for k in (1, 2, 3):
            text = clean(r.get(f"part_{k}", ""))
            dept = clean(r.get(f"department_{k}", ""))
            if not text and not dept:
                continue
            if not text or dept not in dept_inst:
                errors.append(f"row {n}: part_{k} needs text and one of these departments: "
                              f"{sorted(dept_inst)} (got '{dept}')")
                continue
            if parts:
                conns.append(r.get(f"connector_{k - 1}", ""))
            sid = f"HW-{n}-{k}"
            parts.append({"source_id": sid, "institution": dept_inst[dept], "department": dept,
                          "text": text, "language": language(text), "translated": False})
            rows.append({**parts[-1], "split": "handwritten_test", "original_source_id": "",
                         "n_words": len(tokenize(text)), "key": compare_key(text)})
        if not parts:
            continue
        raw, toks, tags, subs, (cwords, unseen, joins) = build_record(parts, None, "handwritten_test", conns)
        insts = {s["institution"] for s in subs}
        kind = ("single" if len(subs) == 1 else "three" if len(subs) == 3
                else "two_cross" if len(insts) == 2 else "two_same")
        records.append({
            "complaint_id": f"HW-{n:04d}", "split": "handwritten_test", "complaint_type": kind,
            "num_sub_complaints": len(subs), "raw_complaint_text": raw, "tokens": toks,
            "bio_tags": tags, "sub_complaints": subs,
            "target_institutions": [s["institution"] for s in subs],
            "target_departments": [s["department"] for s in subs],
            "connector_words": cwords, "unseen_connector": unseen, "style": "handwritten",
            "join_types": joins, "has_translated_part": False, "has_mixed_part": False,
            "has_merged_part": False, "noisy": False,
            "language_swap": any(is_swap(s) for s in subs),
            "is_fake": False,
        })
    if errors:
        print(f"\n{len(errors)} problems in {HANDWRITTEN_FILE}:")
        for e in errors[:30]:
            print("  ", e)
        sys.exit(1)
    return records, rows


# ---------------------------------------------------------------- checks
def check(records, src):
    errors = []
    test_only = all_connector_words(test_only=True)
    normal = all_connector_words(test_only=False)
    overlap = test_only & normal
    if overlap:
        errors.append(f"test-only connectors also in the normal list: {overlap}")
    dept_inst = {(r.department): r.institution for r in src.itertuples()}
    key_split = dict(zip(src["source_id"], src["split"]))
    all_text = Counter()
    for split, recs in records.items():
        for r in recs:
            cid, toks, tags = r["complaint_id"], r["tokens"], r["bio_tags"]
            all_text[r["raw_complaint_text"]] += 1
            if toks != tokenize(r["raw_complaint_text"]):
                errors.append(f"{cid}: tokens do not match the text")
            if len(toks) != len(tags):
                errors.append(f"{cid}: {len(toks)} tokens but {len(tags)} tags")
            if set(tags) - {"B", "I", "O"}:
                errors.append(f"{cid}: unknown tag")
            for i, t in enumerate(tags):
                if t == "I" and (i == 0 or tags[i - 1] == "O"):
                    errors.append(f"{cid}: I tag at {i} not inside a span")
            if tags.count("B") != len(r["sub_complaints"]):
                errors.append(f"{cid}: B count != number of sub-complaints")
            covered = set()
            for s in r["sub_complaints"]:
                a, b = s["token_start"], s["token_end"]
                covered.update(range(a, b))
                if toks[a:b] != tokenize(s["text"]):
                    errors.append(f"{cid}: span tokens != sub-complaint text")
                if tags[a:b] != ["B"] + ["I"] * (b - a - 1):
                    errors.append(f"{cid}: span tags wrong")
                if r["raw_complaint_text"][s["char_start"]:s["char_end"]] != s["text"]:
                    errors.append(f"{cid}: char span wrong")
                if dept_inst.get(s["department"]) != s["institution"]:
                    errors.append(f"{cid}: department/institution mismatch")
                for sid in s["source_id"].split("+"):          # merged parts: two sources
                    if key_split.get(sid) != split:
                        errors.append(f"{cid}: LEAKAGE - source {sid} is not in {split}")
            for i, t in enumerate(tags):
                if i not in covered and t != "O":
                    errors.append(f"{cid}: connector token not O")
            used = {w.lower().strip(",.;:!? ") for w in r["connector_words"] if w}
            if split in ("train", "validation") and used & test_only:
                errors.append(f"{cid}: LEAKAGE - test-only connector {used & test_only} in {split}")
            if split in SPLIT_RATIO and r["unseen_connector"] != bool(used & test_only):
                errors.append(f"{cid}: unseen_connector flag wrong")
            if split == "test" and r["has_translated_part"]:
                errors.append(f"{cid}: LEAKAGE - translated complaint in the test split")
            if r["complaint_type"] == "two_cross" and len(set(r["target_institutions"])) != 2:
                errors.append(f"{cid}: two_cross but not two institutions")
            if r["complaint_type"] == "two_same" and len(set(r["target_institutions"])) != 1:
                errors.append(f"{cid}: two_same but two institutions")
            if r["complaint_type"] != "single" and \
                    len(set(r["target_departments"])) != r["num_sub_complaints"]:
                errors.append(f"{cid}: repeated department")
    dups = [t for t, n in all_text.items() if n > 1]
    if dups:
        errors.append(f"{len(dups)} record texts appear more than once")
    return errors


# ---------------------------------------------------------------- output
def relabel_summary(src, lock_info):
    """v5: lines for dataset_stats.txt about the relabelled LECO data and the split lock."""
    lines = ["\n== Relabelling (v5)", f"  LECO labels from: {LECO_FILE}",
             f"  split lock ({lock_info['file']}): {lock_info['status']}"]
    for k, v in lock_info.items():
        if k not in ("file", "status"):
            lines.append(f"  {k}: {v}")
    for inst in ("LECO", "MC"):
        part = src[src.institution == inst]
        lines.append(f"  {inst}: {len(part)} complaints, split kept from v4 {int(part.split_locked.sum())}, "
                     f"new hash split {int((~part.split_locked).sum())}")
    leco = src[src.institution == "LECO"]
    unmatched = leco[~leco.split_locked]
    if lock_info.get("status") == "used" and len(unmatched):
        OUT_DIR.mkdir(exist_ok=True)
        unmatched[["text", "department", "split"]].to_excel(OUT_DIR / "split_lock_unmatched.xlsx", index=False)
        lines.append(f"  LECO complaints NOT found in v4 (new hash split): {len(unmatched)} "
                     f"-> listed in {OUT_DIR / 'split_lock_unmatched.xlsx'}")
    lines.append("\n  LECO complaints per department and split (v5 labels):")
    t = leco.groupby(["department", "split"]).size().unstack(fill_value=0).reindex(
        columns=list(SPLIT_RATIO), fill_value=0)
    t["total"] = t.sum(axis=1)
    t["test %"] = (100 * t["test"] / t["total"]).round(1)
    lines.append("  " + t.to_string().replace("\n", "\n  "))
    known = leco[leco.v4_department != ""]
    if len(known):
        moved = known[known.department != known.v4_department]
        lines.append(f"\n  LECO complaints also in v4: {len(known)}; department changed: {len(moved)} "
                     f"({100 * len(moved) / len(known):.1f}%)")
        for sp in SPLIT_RATIO:
            k = known[known.split == sp]
            m = (k.department != k.v4_department).sum()
            lines.append(f"    {sp:<11}: {m} of {len(k)} changed")
        tr = pd.crosstab(known.v4_department, known.department, margins=True, margins_name="Total")
        tr.index.name, tr.columns.name = "v4 \\ v5", None
        lines.append("  v4 department (rows) -> v5 department (columns):")
        lines.append("  " + tr.to_string().replace("\n", "\n  "))
    print("\n".join(lines))
    return lines


def write_jsonl_only(records, out_dir, drop_same_issue_train=False):
    """v6: the no_neg variant - same files, but train without the same-issue records."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = {}
    for split, recs in records.items():
        if split == "handwritten_test":
            continue
        keep = [r for r in recs if not (drop_same_issue_train and split == "train" and r.get("same_issue"))]
        n[split] = len(keep)
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "dataset_stats.txt").write_text(
        "== Variant no_neg: same as with_neg, but train WITHOUT same-issue records\n"
        + "\n".join(f"  {k}: {v} records" for k, v in n.items()), encoding="utf-8")


def write_outputs(records, src, usage, dropped, tr_info, relabel_info=(), write_view=True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, recs in records.items():
        with open(OUT_DIR / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (pd.ExcelWriter(OUT_DIR / "dataset_view.xlsx", engine="openpyxl") if write_view
          else _NoWriter()) as xl:
        for split, recs in (records.items() if write_view else []):
            rows = []
            for r in recs:
                row = {"complaint_id": r["complaint_id"], "complaint_type": r["complaint_type"],
                       "raw_complaint_text": r["raw_complaint_text"]}
                for k in range(3):
                    s = r["sub_complaints"][k] if k < len(r["sub_complaints"]) else None
                    row[f"sub_complaint_{k + 1}"] = s["text"] if s else ""
                    row[f"institution_{k + 1}"] = s["institution"] if s else ""
                    row[f"department_{k + 1}"] = s["department"] if s else ""
                    row[f"language_{k + 1}"] = s["language"] if s else ""
                    row[f"translated_{k + 1}"] = s["translated"] if s else ""
                row["tokens"] = " | ".join(r["tokens"])
                row["bio_tags"] = " ".join(r["bio_tags"])
                row["connector_words"] = " | ".join(w for w in r["connector_words"] if w)
                row["unseen_connector"] = r["unseen_connector"]
                row["style"] = r.get("style", "")
                row["join_types"] = " | ".join(r.get("join_types", []))
                row["language_swap"] = r["language_swap"]
                row["is_fake"] = r["is_fake"]
                rows.append(row)
            pd.DataFrame(rows).to_excel(xl, sheet_name=split[:31], index=False)

    s = src.copy()
    s["times_used"] = s["source_id"].map(usage).fillna(0).astype(int)
    s.drop(columns=["key"]).to_excel(OUT_DIR / "source_split.xlsx", index=False)

    main_recs = {k: records[k] for k in SPLIT_RATIO}
    real = s[~s.translated]
    lines = ["== Dataset version 5",
             f"  LECO labels: {LECO_FILE} (relabelled with written rules + hand review)",
             "  split: v4 split kept for every complaint found in v4 (split lock); new complaints",
             "         per department, by a hash of the complaint text (stable), 80/10/10"]
    lines += list(relabel_info)
    lines.append("\n== Sources (real complaints)")
    for k, v in dropped.items():
        lines.append(f"  removed - {k}: {v}")
    t = real.groupby(["institution", "department", "split"]).size().unstack(fill_value=0)
    lines.append(t.to_string())

    lines.append("\n== Translations (NLLB-200)")
    for k, v in tr_info.items():
        lines.append(f"  {k}: {v}")
    tr = s[s.translated]
    if len(tr):
        lines.append(tr.groupby(["institution", "department", "split"]).size()
                     .unstack(fill_value=0).to_string())
    lines.append("  language of all source complaints (real + translated), train split:")
    lang = s[s.split == "train"].groupby(["institution", "language"]).size().unstack(fill_value=0)
    lines.append("  " + lang.to_string().replace("\n", "\n  "))

    lines.append(f"\n  multi-topic eligible (<= {MAX_SEGMENT_WORDS} words): "
                 f"{(s.n_words <= MAX_SEGMENT_WORDS).sum()} of {len(s)}")
    lines.append("\n== v6 same-issue records (one real multi-sentence complaint = ONE sub-complaint)")
    for sp, recs in main_recs.items():
        si = [r for r in recs if r.get("same_issue")]
        lines.append(f"  {sp:<11}: {len(si):>5}   (kept full stops {sum(r['same_issue_join'] == 'stop' for r in si)}, "
                     f"full stops -> commas {sum(r['same_issue_join'] == 'comma' for r in si)})")
    lines.append("\n== Records per split and type")
    tab = pd.DataFrame([(r["split"], r["complaint_type"]) for recs in main_recs.values()
                        for r in recs], columns=["split", "type"])
    lines.append(tab.groupby(["type", "split"]).size().unstack(fill_value=0)
                 [list(SPLIT_RATIO)].to_string())
    total = len(tab)
    for sp in SPLIT_RATIO:
        n = (tab.split == sp).sum()
        lines.append(f"  {sp:<11}: {n:>6}  ({100 * n / total:.1f}%)")
    lines.append("\n== Records with a translated part / with a language-swapped part")
    for sp, recs in main_recs.items():
        lines.append(f"  {sp:<11}: translated {sum(r['has_translated_part'] for r in recs):>5}"
                     f"   language swap {sum(r['language_swap'] for r in recs):>5}   of {len(recs)}")
    lines.append("\n== Sub-complaints per department (train + validation + test)")
    dc = Counter((sc["institution"], sc["department"]) for recs in main_recs.values()
                 for r in recs for sc in r["sub_complaints"])
    for (i, d), n in sorted(dc.items()):
        lines.append(f"  {i:<5} {d:<22}: {n}")
    te = [r for r in records["test"] if r["complaint_type"] != "single"]
    n_un = sum(r["unseen_connector"] for r in te)
    lines.append(f"\n== Test multi-topic records with a test-only (unseen) connector: "
                 f"{n_un} of {len(te)}")
    lines.append("\n== v3 record styles (multi-topic records)")
    multi = [r for recs in main_recs.values() for r in recs if r["complaint_type"] != "single"]
    for sp, recs in main_recs.items():
        m = [r for r in recs if r["complaint_type"] != "single"]
        lines.append(f"  {sp:<11}: full {sum(r['style'] == 'full' for r in m):>5}   "
                     f"clause {sum(r['style'] == 'clause' for r in m):>5}")
    lines.append(f"  sources with a usable short clause: {(s['clause'] != '').sum()} of {len(s)}")
    lines.append("\n== Joins between sub-complaints, by record style (all splits)")
    for style in ["full", "clause"]:
        jc = Counter(j for r in multi if r["style"] == style for j in r["join_types"])
        lines.append(f"  {style:<6}: " + ", ".join(f"{k} {n}" for k, n in jc.most_common()))
    cw = Counter(w for r in multi for w in r["connector_words"] if w)
    lines.append("  most used connector words: " + ", ".join(f"{w} ({n})" for w, n in cw.most_common(12)))
    lines.append("\n== Other v3 features (all splits)")
    subs_all = [x for recs in main_recs.values() for r in recs for x in r["sub_complaints"]]
    lines.append(f"  sub-complaints with noise (typos etc.): {sum(x['noisy'] for x in subs_all)} of {len(subs_all)}")
    lines.append(f"  sub-complaints that are 2 same-department issues (not split): "
                 f"{sum(x['merged'] for x in subs_all)}")
    lines.append(f"  sub-complaints from mixed-language complaints: {sum(x['mixed'] for x in subs_all)}")
    lines.append("\n== Languages inside multi-topic records")
    lc = Counter("+".join(sorted({sc["language"] for sc in r["sub_complaints"]}))
                 for recs in main_recs.values() for r in recs if r["complaint_type"] != "single")
    for k, n in lc.items():
        lines.append(f"  {k:<6}: {n}")
    used = s[s.times_used > 0]
    lines.append("\n== Re-use of source complaints in records")
    for (i, d), g in used.groupby(["institution", "department"]):
        lines.append(f"  {i:<5} {d:<22}: mean {g.times_used.mean():.1f}, max {g.times_used.max()}")
    lens = [len(r["tokens"]) for recs in main_recs.values() for r in recs]
    lines.append(f"\n== Record length (words): median {pd.Series(lens).median():.0f}, "
                 f"max {max(lens)}")

    hw = records.get("handwritten_test", [])
    lines.append("\n== Hand-written test set")
    if not hw:
        lines.append(f"  {HANDWRITTEN_FILE} not found - not built")
    else:
        lines.append(f"  complaints: {len(hw)}   with a language-swapped part: "
                     f"{sum(r['language_swap'] for r in hw)}")
        lines.append("  by type: " + ", ".join(f"{k} {v}" for k, v in
                                               Counter(r["complaint_type"] for r in hw).items()))
        sc = Counter((x["institution"], x["language"]) for r in hw for x in r["sub_complaints"])
        lines.append("  parts by institution/language: " +
                     ", ".join(f"{i}-{l} {n}" for (i, l), n in sorted(sc.items())))
    (OUT_DIR / "dataset_stats.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def build_one(src, dropped, relabel_info, out_name, write_view):
    """Translations, generation, checks and both output variants for one split."""
    global OUT_DIR
    src, tr_info = add_translations(src)
    src, tr_info["mixed-language versions added (v3)"] = add_mixed(src)
    src["mixed"] = src["mixed"].fillna(False).astype(bool)
    src["translated"] = src["translated"].fillna(False).astype(bool)
    src["clause"] = src["text"].apply(lambda t: short_clause(t) or "")   # short issue clause or ""
    records, usage = generate(src)

    hw_records, hw_rows = build_handwritten(src) if out_name == "holdout" else ([], [])
    check_src = src
    if hw_records:
        hw = pd.DataFrame(hw_rows)
        copied = hw[hw["key"].isin(set(src["key"]))]
        if len(copied):
            print(f"\n{len(copied)} hand-written parts are the same as a real complaint "
                  f"(rows {sorted({s.split('-')[1] for s in copied.source_id})}). "
                  "Hand-written complaints must be new text - change them.")
            sys.exit(1)
        records["handwritten_test"] = hw_records
        check_src = pd.concat([src, hw], ignore_index=True)

    errors = check(records, check_src)
    if errors:
        print(f"\n{len(errors)} CHECK FAILURES - dataset not written. First ones:")
        for e in errors[:20]:
            print("  ", e)
        sys.exit(1)
    OUT_DIR = OUT_ROOT / "with_neg" / out_name
    write_outputs(records, src, usage, dropped, tr_info, relabel_info, write_view=write_view)
    write_jsonl_only(records, OUT_ROOT / "no_neg" / out_name, drop_same_issue_train=True)
    print(f"\nAll checks passed. Written: {OUT_DIR}/ and {OUT_ROOT / 'no_neg' / out_name}/")


def main() -> None:
    import argparse
    global SPLIT_RATIO
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "holdout"], default="cv")
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--only-fold", type=int, default=None, help="build just this fold")
    ap.add_argument("--no-view", action="store_true", help="skip dataset_view.xlsx (faster)")
    a = ap.parse_args()

    src0, dropped = load_sources()
    if a.mode == "holdout":
        previous, lock_info = load_previous_split()
        src = split_sources(src0, previous)
        relabel_info = relabel_summary(src, lock_info)
        build_one(src, dropped, relabel_info, "holdout", write_view=not a.no_view)
        return

    SPLIT_RATIO = dict(CV_SPLIT_RATIO)
    src0 = assign_folds(src0, a.folds)
    folds = [a.only_fold] if a.only_fold is not None else list(range(a.folds))
    for k in folds:
        print(f"\n{'#' * 30} FOLD {k} of {a.folds} {'#' * 30}")
        src = split_for_fold(src0, k)
        t = src.groupby(["institution", "department", "split"]).size().unstack(fill_value=0)
        info = [f"\n== 5-fold cross-validation: fold {k} (test = fold {k}, 70/10/20)",
                "  " + t.to_string().replace("\n", "\n  ")]
        build_one(src, dropped, info, f"fold_{k}", write_view=(k == folds[0] and not a.no_view))


if __name__ == "__main__":
    main()
