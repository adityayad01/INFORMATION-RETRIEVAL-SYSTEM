import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.metrics.distance import edit_distance
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

DEFAULT_CORPUS = (
    "Information retrieval finds documents fast.\n"
    "Boolean retrieval uses AND and NOT queries.\n"
    "Edit distance fixes spelling errors in queries."
)


# ---------------------------------------------------------
# 1. NLTK Setup & Caching
# ---------------------------------------------------------
@st.cache_resource
def setup_nltk() -> Tuple[Set[str], PorterStemmer, WordNetLemmatizer]:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)

    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    return stop_words, stemmer, lemmatizer


# ---------------------------------------------------------
# 2. Corpus Loading Helper
# ---------------------------------------------------------
def load_corpus_documents(
    corpus_source: str,
    custom_text: str,
    uploaded_files: Optional[List[st.runtime.uploaded_file_manager.UploadedFile]],
    txt_split_mode: str,
) -> Tuple[Dict[str, str], int, List[str]]:
    documents_map: Dict[str, str] = {}
    messages: List[str] = []
    uploaded_file_count = 0

    if corpus_source == "Default Sample Corpus":
        sample_lines = [line.strip() for line in DEFAULT_CORPUS.splitlines() if line.strip()]
        for i, line in enumerate(sample_lines):
            documents_map[f"Doc {i + 1}"] = line
        messages.append("info:Using 3 preloaded sample documents.")
        return documents_map, 0, messages

    if corpus_source == "Custom Text (One Doc Per Line)":
        lines = [line.strip() for line in custom_text.splitlines() if line.strip()]
        for i, line in enumerate(lines):
            documents_map[f"Doc {i + 1}"] = line
        return documents_map, 0, messages

    if not uploaded_files:
        return documents_map, 0, messages

    uploaded_file_count = len(uploaded_files)
    doc_counter = 1

    for up_file in uploaded_files:
        fname = up_file.name
        if fname.lower().endswith(".txt"):
            raw_content = up_file.getvalue().decode("utf-8", errors="ignore").strip()
            if not raw_content:
                messages.append(f"warning:'{fname}' is empty and was skipped.")
                continue

            if txt_split_mode == "Entire file = 1 document":
                documents_map[f"Doc {doc_counter} ({fname})"] = raw_content
                doc_counter += 1
            elif txt_split_mode == "Split by blank line (paragraphs)":
                paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_content) if p.strip()]
                for idx, para in enumerate(paragraphs, start=1):
                    documents_map[f"Doc {doc_counter} ({fname} P{idx})"] = para
                    doc_counter += 1
            else:
                lines = [ln.strip() for ln in raw_content.splitlines() if ln.strip()]
                for idx, ln in enumerate(lines, start=1):
                    documents_map[f"Doc {doc_counter} ({fname} L{idx})"] = ln
                    doc_counter += 1

        elif fname.lower().endswith(".csv"):
            try:
                df_up = pd.read_csv(up_file)
            except Exception as exc:
                messages.append(f"error:Could not read '{fname}': {exc}")
                continue

            if df_up.empty:
                messages.append(f"warning:'{fname}' has no rows.")
                continue

            preferred_cols = [
                c
                for c in df_up.columns
                if c.lower() in {"text", "content", "document", "body", "abstract"}
            ]
            default_col = preferred_cols[0] if preferred_cols else df_up.columns[0]
            selected_col = st.selectbox(
                f"Text column in {fname}",
                options=list(df_up.columns),
                index=list(df_up.columns).index(default_col),
                key=f"csv_col_{fname}",
            )
            for idx, val in enumerate(df_up[selected_col].dropna(), start=1):
                clean_val = str(val).strip()
                if clean_val and not re.fullmatch(r"[-+]?\d+(\.\d+)?", clean_val):
                    documents_map[f"Doc {doc_counter} ({fname} R{idx})"] = clean_val
                    doc_counter += 1

    return documents_map, uploaded_file_count, messages


# ---------------------------------------------------------
# 3. Consistent Text Preprocessing Pipeline
# ---------------------------------------------------------
def _apply_normalization(
    word: str,
    use_stemmer: bool,
    use_lemmatizer: bool,
    stemmer: PorterStemmer,
    lemmatizer: WordNetLemmatizer,
) -> str:
    term = word
    if use_stemmer:
        term = stemmer.stem(term)
    if use_lemmatizer:
        term = lemmatizer.lemmatize(term)
    return term


def preprocess_document(
    text: str,
    remove_stops: bool,
    use_stemmer: bool,
    use_lemmatizer: bool,
    stop_words: Set[str],
    stemmer: PorterStemmer,
    lemmatizer: WordNetLemmatizer,
) -> Dict[str, object]:
    lower_text = text.lower()
    raw_tokens = word_tokenize(lower_text)
    word_tokens = [tok for tok in raw_tokens if re.fullmatch(r"[a-z]+", tok)]

    if remove_stops:
        removed_stops = [tok for tok in word_tokens if tok in stop_words]
        filtered_words = [tok for tok in word_tokens if tok not in stop_words]
    else:
        removed_stops = []
        filtered_words = list(word_tokens)

    final_terms: List[str] = []
    changed_count = 0
    for w in filtered_words:
        norm = _apply_normalization(w, use_stemmer, use_lemmatizer, stemmer, lemmatizer)
        if norm != w:
            changed_count += 1
        if norm and re.fullmatch(r"[a-z]+", norm):
            final_terms.append(norm)

    return {
        "raw_tokens": raw_tokens,
        "word_tokens": word_tokens,
        "removed_stops": removed_stops,
        "filtered_words": filtered_words,
        "final_terms": final_terms,
        "term_counts": Counter(final_terms),
        "changed_count": changed_count,
    }


def normalize_query_term(
    raw_term: str,
    remove_stops: bool,
    use_stemmer: bool,
    use_lemmatizer: bool,
    stop_words: Set[str],
    stemmer: PorterStemmer,
    lemmatizer: WordNetLemmatizer,
) -> str:
    cleaned = re.sub(r"[^a-z]", "", raw_term.lower())
    if not cleaned:
        return ""
    if remove_stops and cleaned in stop_words:
        return ""
    norm = _apply_normalization(cleaned, use_stemmer, use_lemmatizer, stemmer, lemmatizer)
    return norm if re.fullmatch(r"[a-z]+", norm) else ""


# ---------------------------------------------------------
# 4. Term-Document Incidence Matrix & Inverted Index
# ---------------------------------------------------------
def build_indices(
    doc_terms: Dict[str, List[str]]
) -> Tuple[pd.DataFrame, Dict[str, List[str]], Counter]:
    doc_ids = list(doc_terms.keys())
    doc_counters = {doc_id: Counter(terms) for doc_id, terms in doc_terms.items()}
    corpus_term_freq: Counter = Counter()
    for cnt in doc_counters.values():
        corpus_term_freq.update(cnt)

    vocab = sorted(corpus_term_freq.keys())
    matrix_rows: Dict[str, List[int]] = {}
    inverted_index: Dict[str, List[str]] = {}

    for term in vocab:
        row_bits: List[int] = []
        postings: List[str] = []
        for doc_id in doc_ids:
            present = 1 if doc_counters[doc_id][term] > 0 else 0
            row_bits.append(present)
            if present:
                postings.append(doc_id)
        matrix_rows[term] = row_bits
        inverted_index[term] = postings

    incidence_df = pd.DataFrame.from_dict(
        matrix_rows, orient="index", columns=doc_ids
    )
    incidence_df.index.name = "Term"
    return incidence_df, inverted_index, corpus_term_freq


# ---------------------------------------------------------
# 5. Boolean Query Evaluation (AND, OR, NOT, Parentheses)
# ---------------------------------------------------------
def _apply_boolean_op(
    operator: str,
    stack: List[Set[str]],
    all_docs: Set[str],
) -> Optional[str]:
    if operator == "NOT":
        if not stack:
            return "Invalid NOT operator placement."
        operand = stack.pop()
        stack.append(all_docs - operand)
        return None
    if operator == "AND":
        if len(stack) < 2:
            return "Invalid AND operator expression."
        right = stack.pop()
        left = stack.pop()
        stack.append(left & right)
        return None
    if operator == "OR":
        if len(stack) < 2:
            return "Invalid OR operator expression."
        right = stack.pop()
        left = stack.pop()
        stack.append(left | right)
        return None
    return f"Unsupported operator: {operator}"


def evaluate_boolean_query(
    query: str,
    all_docs: List[str],
    incidence_df: pd.DataFrame,
    inverted_index: Dict[str, List[str]],
    remove_stops: bool,
    use_stemmer: bool,
    use_lemmatizer: bool,
    stop_words: Set[str],
    stemmer: PorterStemmer,
    lemmatizer: WordNetLemmatizer,
) -> Tuple[List[str], List[Dict[str, str]], str]:
    if not query.strip():
        return [], [], "Please enter a boolean query."

    raw_tokens = re.findall(r"\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+", query.strip())
    if not raw_tokens:
        return [], [], "No valid tokens found in the query."

    precedence = {"NOT": 3, "AND": 2, "OR": 1}
    output_queue: List[str] = []
    operator_stack: List[str] = []
    lookup_rows: List[Dict[str, str]] = []
    seen_terms: Set[str] = set()

    for tok in raw_tokens:
        upper = tok.upper()
        if upper in precedence:
            while (
                operator_stack
                and operator_stack[-1] != "("
                and precedence.get(operator_stack[-1], 0) >= precedence[upper]
            ):
                output_queue.append(operator_stack.pop())
            operator_stack.append(upper)
        elif tok == "(":
            operator_stack.append(tok)
        elif tok == ")":
            while operator_stack and operator_stack[-1] != "(":
                output_queue.append(operator_stack.pop())
            if operator_stack and operator_stack[-1] == "(":
                operator_stack.pop()
            else:
                return [], [], "Mismatched parentheses in query."
        else:
            norm_term = normalize_query_term(
                tok,
                remove_stops=remove_stops,
                use_stemmer=use_stemmer,
                use_lemmatizer=use_lemmatizer,
                stop_words=stop_words,
                stemmer=stemmer,
                lemmatizer=lemmatizer,
            )
            key = f"{tok}->{norm_term}"
            if key not in seen_terms:
                seen_terms.add(key)
                if norm_term and norm_term in inverted_index:
                    postings = inverted_index[norm_term]
                    bit_vec = [int(x) for x in incidence_df.loc[norm_term].tolist()]
                    lookup_rows.append({
                        "Raw Query Term": tok,
                        "Normalized Term": norm_term,
                        "Incidence Vector": "".join(str(b) for b in bit_vec),
                        "Postings List": ", ".join(postings),
                    })
                elif norm_term:
                    lookup_rows.append({
                        "Raw Query Term": tok,
                        "Normalized Term": norm_term,
                        "Incidence Vector": "0" * len(all_docs),
                        "Postings List": "None (not in indexed vocabulary)",
                    })
                else:
                    lookup_rows.append({
                        "Raw Query Term": tok,
                        "Normalized Term": "(filtered out)",
                        "Incidence Vector": "-",
                        "Postings List": "Removed by stop-word or word filter",
                    })
            output_queue.append(f"TERM:{norm_term}")

    while operator_stack:
        top = operator_stack.pop()
        if top == "(":
            return [], [], "Mismatched parentheses in query."
        output_queue.append(top)

    all_doc_set = set(all_docs)
    eval_stack: List[Set[str]] = []

    for item in output_queue:
        if item.startswith("TERM:"):
            term = item.split(":", 1)[1]
            eval_stack.append(set(inverted_index.get(term, [])))
        else:
            err = _apply_boolean_op(item, eval_stack, all_doc_set)
            if err:
                return [], [], err

    if len(eval_stack) != 1:
        return [], [], "Could not parse boolean query. Check AND, OR, and NOT operators."

    matched_set = eval_stack[0]
    matched_docs = [doc_id for doc_id in all_docs if doc_id in matched_set]
    return matched_docs, lookup_rows, ""


# ---------------------------------------------------------
# 6. Permuterm Index & Wildcard Matching
# ---------------------------------------------------------
def generate_permuterm_rotations(word: str) -> List[Tuple[str, str]]:
    clean = re.sub(r"[^a-z]", "", word.strip().lower())
    if not clean:
        return []
    marked = f"{clean}$"
    return [(marked[i:] + marked[:i], clean) for i in range(len(marked))]


def build_permuterm_table(terms: List[str]) -> List[Dict[str, str]]:
    entries: List[Tuple[str, str]] = []
    for term in sorted(set(terms)):
        for rot, orig in generate_permuterm_rotations(term):
            entries.append((rot, orig))
    entries.sort(key=lambda pair: pair[0])
    return [{"Permuterm Key": rot, "Original Term": orig} for rot, orig in entries]


def match_wildcard_terms(pattern: str, candidate_words: List[str]) -> Tuple[str, List[str]]:
    pat = pattern.strip().lower()
    if not pat or "*" not in pat:
        return "", []

    parts = pat.split("*")
    if len(parts) == 2:
        prefix, suffix = parts
        rotated_query = f"{suffix}${prefix}"
        matches = []
        for word in sorted(set(candidate_words)):
            rotations = [r for r, _ in generate_permuterm_rotations(word)]
            if any(r.startswith(rotated_query) for r in rotations):
                matches.append(word)
        return rotated_query, matches

    regex_pat = "^" + re.escape(pat).replace(r"\*", ".*") + "$"
    matches = [w for w in sorted(set(candidate_words)) if re.fullmatch(regex_pat, w)]
    return f"regex({regex_pat})", matches


# ---------------------------------------------------------
# 7. Edit Distance (NLTK edit_distance + Step Trace)
# ---------------------------------------------------------
def compute_edit_distance(
    source: str,
    target: str,
    substitution_cost: int = 1,
    transpositions: bool = False,
) -> Tuple[int, List[Dict[str, str]]]:
    s = source.strip().lower()
    t = target.strip().lower()
    distance = edit_distance(
        s,
        t,
        substitution_cost=substitution_cost,
        transpositions=transpositions,
    )

    m, n = len(s), len(t)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub_cost = 0 if s[i - 1] == t[j - 1] else substitution_cost
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + sub_cost,
            )

    steps: List[Dict[str, str]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_cost = 0 if s[i - 1] == t[j - 1] else substitution_cost
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost:
                op = "Match (No Change)" if sub_cost == 0 else "Substitute"
                steps.append({
                    "Operation": op,
                    "Source Char": s[i - 1],
                    "Target Char": t[j - 1],
                    "Step Cost": str(sub_cost),
                })
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            steps.append({
                "Operation": "Delete",
                "Source Char": s[i - 1],
                "Target Char": "-",
                "Step Cost": "1",
            })
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            steps.append({
                "Operation": "Insert",
                "Source Char": "-",
                "Target Char": t[j - 1],
                "Step Cost": "1",
            })
            j -= 1

    steps.reverse()
    return distance, steps


def interpret_edit_distance(distance: int, s_len: int, t_len: int) -> str:
    max_len = max(s_len, t_len, 1)
    if distance == 0:
        return "0 — Both words are identical."
    ratio = distance / max_len
    if ratio <= 0.35:
        return f"{distance} — Very close spelling (minor typo or small variation)."
    if ratio <= 0.67:
        return f"{distance} — Moderate difference (several character changes needed)."
    return f"{distance} — High difference (many edits required to transform one word into the other)."


# ---------------------------------------------------------
# 8. Streamlit App Layout
# ---------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Information Retrieval System (IRS)",
        layout="wide",
    )
    stop_words, stemmer, lemmatizer = setup_nltk()

    st.title("Information Retrieval System (IRS)")
    st.caption(
        "NLTK Preprocessing, Term-Document Incidence Matrix, Inverted Index, Boolean Query, "
        "Permuterm Index & Edit Distance."
    )

    with st.sidebar:
        st.header("Corpus & Preprocessing")

        corpus_source = st.radio(
            "Corpus Source",
            options=[
                "Default Sample Corpus",
                "Custom Text (One Doc Per Line)",
                "Upload Documents (.txt or .csv)",
            ],
            key="corpus_source",
        )

        custom_text = ""
        uploaded_files = None
        txt_split_mode = "Entire file = 1 document"

        if corpus_source == "Custom Text (One Doc Per Line)":
            custom_text = st.text_area(
                "Documents (one per line)",
                value=DEFAULT_CORPUS,
                key="custom_corpus_text",
                height=130,
            )
        elif corpus_source == "Upload Documents (.txt or .csv)":
            uploaded_files = st.file_uploader(
                "Upload .txt or .csv files",
                type=["txt", "csv"],
                accept_multiple_files=True,
            )
            txt_split_mode = st.selectbox(
                ".txt Document Splitting",
                options=[
                    "Entire file = 1 document",
                    "Split by blank line (paragraphs)",
                    "Each non-empty line = 1 document",
                ],
                key="txt_split_mode",
            )

        documents_map, uploaded_file_count, load_msgs = load_corpus_documents(
            corpus_source=corpus_source,
            custom_text=custom_text,
            uploaded_files=uploaded_files,
            txt_split_mode=txt_split_mode,
        )
        for msg in load_msgs:
            level, text_msg = msg.split(":", 1)
            if level == "info":
                st.info(text_msg)
            elif level == "warning":
                st.warning(text_msg)
            elif level == "error":
                st.error(text_msg)

        st.divider()
        remove_stops = st.toggle(
            "Remove Stop Words",
            value=True,
            help="Removes frequent English stop words using NLTK.",
        )
        use_stemmer = st.toggle(
            "Stemmer (Porter)",
            value=True,
            help="Strips word suffixes (e.g., 'queries' -> 'queri').",
        )
        use_lemmatizer = st.toggle(
            "Lemmatization (WordNet)",
            value=False,
            help="Maps words to base forms (e.g., 'queries' -> 'query').",
        )

    if not documents_map:
        st.warning(
            "No valid text documents loaded. Select Default Sample Corpus, enter text, "
            "or upload .txt/.csv files."
        )
        return

    preprocessed_all: Dict[str, Dict[str, object]] = {
        doc_id: preprocess_document(
            text=text,
            remove_stops=remove_stops,
            use_stemmer=use_stemmer,
            use_lemmatizer=use_lemmatizer,
            stop_words=stop_words,
            stemmer=stemmer,
            lemmatizer=lemmatizer,
        )
        for doc_id, text in documents_map.items()
    }
    doc_terms: Dict[str, List[str]] = {
        doc_id: list(data["final_terms"]) for doc_id, data in preprocessed_all.items()
    }
    incidence_df, inverted_index, corpus_term_freq = build_indices(doc_terms)
    vocab_terms = sorted(inverted_index.keys())
    raw_word_vocab = sorted(
        {tok for data in preprocessed_all.values() for tok in list(data["word_tokens"])}
    )

    (
        tab_prep,
        tab_incidence,
        tab_inverted,
        tab_boolean,
        tab_permuterm,
        tab_edit,
        tab_learn,
    ) = st.tabs([
        "Preprocessing",
        "Incidence Matrix",
        "Inverted Index",
        "Boolean Query",
        "Permuterm Index",
        "Edit Distance",
        "Functions & Libraries",
    ])

    # ---------------------------------------------------------
    # TAB 1: PREPROCESSING
    # ---------------------------------------------------------
    with tab_prep:
        st.subheader("Text Preprocessing, Statistics & Stemmer vs. Lemmatizer")

        doc_count = len(documents_map)
        total_raw_tokens = sum(len(list(d["raw_tokens"])) for d in preprocessed_all.values())
        total_word_tokens = sum(len(list(d["word_tokens"])) for d in preprocessed_all.values())
        total_removed_stops = sum(len(list(d["removed_stops"])) for d in preprocessed_all.values())
        total_final_terms = sum(len(list(d["final_terms"])) for d in preprocessed_all.values())
        total_changed_terms = sum(int(d["changed_count"]) for d in preprocessed_all.values())
        unique_final_terms = len(vocab_terms)
        avg_terms_per_doc = round(total_final_terms / doc_count, 1) if doc_count else 0.0

        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        r1c1.metric(
            "Uploaded Files",
            uploaded_file_count if corpus_source == "Upload Documents (.txt or .csv)" else doc_count,
        )
        r1c2.metric("Documents", doc_count)
        r1c3.metric("Raw Tokens", total_raw_tokens)
        r1c4.metric("Alphabetic Words", total_word_tokens)

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        r2c1.metric("Stop Words Removed", total_removed_stops)
        r2c2.metric("Indexed Term Occurrences", total_final_terms)
        r2c3.metric("Unique Index Terms", unique_final_terms)
        r2c4.metric("Avg. Terms / Doc", avg_terms_per_doc)

        if use_stemmer and use_lemmatizer:
            st.info(
                f"Both **Stemmer** and **Lemmatization** toggles are ON ({total_changed_terms} word(s) modified): "
                "words are stemmed first, then lemmatized."
            )
        elif use_stemmer:
            st.info(f"Active mode: **Stemmer (PorterStemmer)** is ON ({total_changed_terms} word(s) stemmed).")
        elif use_lemmatizer:
            st.info(
                f"Active mode: **Lemmatization (WordNetLemmatizer)** is ON ({total_changed_terms} word(s) lemmatized)."
            )
        else:
            st.info("Active mode: Neither Stemmer nor Lemmatization is ON — kept cleaned words as-is.")

        prep_table = []
        for doc_id, raw_text in documents_map.items():
            stage = preprocessed_all[doc_id]
            preview_text = raw_text.replace("\n", " ")
            if len(preview_text) > 150:
                preview_text = preview_text[:150] + "..."
            final_list = list(stage["final_terms"])
            prep_table.append({
                "Document": doc_id,
                "Text Preview": preview_text,
                "Words": len(list(stage["word_tokens"])),
                "Stops Removed": len(list(stage["removed_stops"])),
                "Terms Altered": int(stage["changed_count"]),
                "Unique Terms": len(set(final_list)),
                "Complete Final Index Terms": ", ".join(final_list),
            })

        st.dataframe(pd.DataFrame(prep_table), width="stretch", hide_index=True)

        with st.expander("Inspect Complete Final Index Terms Per Document", expanded=False):
            selected_doc = st.selectbox(
                "Select a document to view all final index terms",
                options=list(documents_map.keys()),
                key="full_terms_doc_select",
            )
            full_doc_terms = list(preprocessed_all[selected_doc]["final_terms"])
            st.caption(f"Total final index terms in {selected_doc}: {len(full_doc_terms)}")
            st.code(", ".join(full_doc_terms) if full_doc_terms else "(none)", language="text")

        if "show_stem_lemma_diff" not in st.session_state:
            st.session_state["show_stem_lemma_diff"] = False

        if st.button(
            "Hide Difference Between Stemmer & Lemmatizer"
            if st.session_state["show_stem_lemma_diff"]
            else "Show Difference Between Stemmer & Lemmatizer"
        ):
            st.session_state["show_stem_lemma_diff"] = not st.session_state["show_stem_lemma_diff"]

        if st.session_state["show_stem_lemma_diff"]:
            st.markdown(
                "- **Stemmer (`PorterStemmer`):** Chops off word endings using rule-based suffix stripping. "
                "Fast, but may produce a stem that is not a standalone dictionary word (e.g., `queries` -> `queri`).\n"
                "- **Lemmatization (`WordNetLemmatizer`):** Uses WordNet lexical rules to return a valid base word "
                "(lemma), such as `queries` -> `query` or `indexed` -> `index`."
            )
            sample_words = ["queries", "indexed", "retrieval", "studies", "better"]
            comp_rows = [
                {
                    "Word": w,
                    "PorterStemmer": stemmer.stem(w),
                    "WordNetLemmatizer": lemmatizer.lemmatize(w),
                }
                for w in sample_words
            ]
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    # ---------------------------------------------------------
    # TAB 2: INCIDENCE MATRIX
    # ---------------------------------------------------------
    with tab_incidence:
        st.subheader("Term-Document Incidence Matrix")
        st.write(
            "Each row is a normalized vocabulary term and each column is a document. "
            "**`1`** indicates the term appears in that document; **`0`** indicates it does not."
        )
        st.dataframe(incidence_df, width="stretch")

    # ---------------------------------------------------------
    # TAB 3: INVERTED INDEX
    # ---------------------------------------------------------
    with tab_inverted:
        st.subheader("Inverted Index (Postings Lists)")
        st.write(
            "Maps each normalized term directly to the list of documents (**postings list**) "
            "where it occurs, along with total collection frequency."
        )
        inv_rows = [
            {
                "Term": term,
                "Document Frequency": len(postings),
                "Total Corpus Frequency": corpus_term_freq[term],
                "Postings List (Doc IDs)": ", ".join(postings),
            }
            for term, postings in inverted_index.items()
        ]
        st.dataframe(pd.DataFrame(inv_rows), width="stretch", hide_index=True)

    # ---------------------------------------------------------
    # TAB 4: BOOLEAN QUERY
    # ---------------------------------------------------------
    with tab_boolean:
        st.subheader("Boolean Retrieval Query (`AND`, `OR`, `NOT`)")
        st.write(
            "Evaluates boolean expressions with operator precedence: **`NOT` > `AND` > `OR`** "
            "(parentheses `(...)` override precedence). Each query term is normalized using the "
            "same preprocessing pipeline as the documents."
        )

        q1, q2, q3 = st.columns(3)
        if q1.button("Sample: retrieval AND NOT spelling", width="stretch"):
            st.session_state["bool_query"] = "retrieval AND NOT spelling"
            st.rerun()
        if q2.button("Sample: retrieval OR distance", width="stretch"):
            st.session_state["bool_query"] = "retrieval OR distance"
            st.rerun()
        if q3.button("Sample: (query OR document) AND NOT fast", width="stretch"):
            st.session_state["bool_query"] = "(query OR document) AND NOT fast"
            st.rerun()

        bool_query = st.text_input(
            "Enter Boolean Query",
            value=st.session_state.get("bool_query", "retrieval AND NOT spelling"),
            key="bool_query",
            placeholder="Example: retrieval AND NOT spelling",
        )

        matched_docs, lookup_rows, err_msg = evaluate_boolean_query(
            query=bool_query,
            all_docs=list(documents_map.keys()),
            incidence_df=incidence_df,
            inverted_index=inverted_index,
            remove_stops=remove_stops,
            use_stemmer=use_stemmer,
            use_lemmatizer=use_lemmatizer,
            stop_words=stop_words,
            stemmer=stemmer,
            lemmatizer=lemmatizer,
        )

        if err_msg:
            st.error(err_msg)
        else:
            if lookup_rows:
                st.markdown("#### Query Term Lookup (Incidence Vector & Postings List)")
                st.dataframe(pd.DataFrame(lookup_rows), width="stretch", hide_index=True)

            if matched_docs:
                st.success(f"Matching Documents ({len(matched_docs)}): **{', '.join(matched_docs)}**")
                for doc_id in matched_docs:
                    preview = documents_map[doc_id].replace("\n", " ")
                    if len(preview) > 220:
                        preview = preview[:220] + "..."
                    st.write(f"**{doc_id}:** {preview}")
            else:
                st.warning("No documents matched your boolean query.")

    # ---------------------------------------------------------
    # TAB 5: PERMUTERM INDEX
    # ---------------------------------------------------------
    with tab_permuterm:
        st.subheader("Permuterm Index & Wildcard Rotation Matching")
        st.write(
            "Appends `$` to a word and generates all cyclic rotations. For a wildcard pattern with "
            "`*`, rotating so `*` moves to the end lets you match prefix/suffix entries."
        )

        perm_word = st.text_input(
            "Enter a Word to Inspect Its Rotations",
            value=st.session_state.get("perm_word", "index"),
            key="perm_word",
        )

        rotations = generate_permuterm_rotations(perm_word)
        if not rotations:
            st.info("Enter an alphabetic word above to generate its `$` rotations.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Cyclic Rotations (Generation Order)")
                st.dataframe(
                    pd.DataFrame(
                        [{"Step": i + 1, "Rotated String": r} for i, (r, _) in enumerate(rotations)]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            with c2:
                st.markdown("#### Sorted Permuterm Entries for Word")
                sorted_word_rots = sorted(rotations, key=lambda x: x[0])
                st.dataframe(
                    pd.DataFrame(
                        [{"Permuterm Key": r, "Original Term": orig} for r, orig in sorted_word_rots]
                    ),
                    width="stretch",
                    hide_index=True,
                )

        st.divider()
        st.markdown("#### Wildcard Query Lookup (`*`)")
        wildcard_pat = st.text_input(
            "Wildcard Pattern (use '*' — e.g., info*, ind*, or *ri)",
            value=st.session_state.get("wildcard_pat", "ind*"),
            key="wildcard_pat",
        )
        if "*" in wildcard_pat:
            rot_q, norm_matches = match_wildcard_terms(wildcard_pat, vocab_terms)
            _, raw_matches = match_wildcard_terms(wildcard_pat, raw_word_vocab)
            st.caption(f"Rotated lookup key: `{rot_q}`")

            wc_col1, wc_col2 = st.columns(2)
            with wc_col1:
                st.markdown("**Matches in Normalized Index Terms**")
                if norm_matches:
                    st.success(", ".join(norm_matches))
                else:
                    st.info("No normalized index terms matched.")
            with wc_col2:
                st.markdown("**Matches in Raw Alphabetic Corpus Words**")
                if raw_matches:
                    st.success(", ".join(raw_matches))
                else:
                    st.info("No raw alphabetic corpus words matched.")
        else:
            st.caption("Include `*` in the pattern (for example, `info*`, `ind*`, or `*ri`) to test wildcard matching.")

        with st.expander("Full Corpus Permuterm Index Table"):
            st.dataframe(pd.DataFrame(build_permuterm_table(vocab_terms)), width="stretch", hide_index=True)

    # ---------------------------------------------------------
    # TAB 6: EDIT DISTANCE
    # ---------------------------------------------------------
    with tab_edit:
        st.subheader("Edit Distance Word Transformation")
        st.markdown(
            "**What is Edit Distance?** Edit distance measures the minimum number of single-character "
            "edits—**insertions**, **deletions**, and **substitutions** (plus optional "
            "**transpositions** in `nltk.metrics.distance.edit_distance`)—required to change one word "
            "into another."
        )
        st.markdown(
            "**What does the score mean?** **`0`** means the words are identical. Lower values mean "
            "closer spelling (such as a minor typo), while higher values mean more character edits are needed."
        )

        col_src, col_tgt = st.columns(2)
        with col_src:
            src_word = st.text_input(
                "Source Word",
                value=st.session_state.get("src_word", "query"),
                key="src_word",
            )
        with col_tgt:
            tgt_word = st.text_input(
                "Target Word",
                value=st.session_state.get("tgt_word", "quest"),
                key="tgt_word",
            )

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            sub_cost = st.selectbox(
                "Substitution Cost (`substitution_cost`)",
                options=[1, 2],
                index=0 if st.session_state.get("sub_cost", 1) == 1 else 1,
                key="sub_cost",
                help="Cost of substituting one character for another (default is 1).",
            )
        with opt_col2:
            allow_trans = st.toggle(
                "Allow Transpositions (`transpositions=True`)",
                value=bool(st.session_state.get("allow_transpositions", False)),
                key="allow_transpositions",
                help="Allows adjacent character swaps (e.g., 'ab' -> 'ba') in NLTK edit_distance.",
            )

        if src_word.strip() and tgt_word.strip():
            dist_score, steps = compute_edit_distance(
                src_word,
                tgt_word,
                substitution_cost=int(sub_cost),
                transpositions=allow_trans,
            )
            meaning = interpret_edit_distance(
                dist_score, len(src_word.strip()), len(tgt_word.strip())
            )
            st.metric(
                label=f"Edit Distance ('{src_word.strip().lower()}' -> '{tgt_word.strip().lower()}')",
                value=dist_score,
            )
            st.info(f"**What This Score Means:** {meaning}")

            st.markdown("#### Step-by-Step Character Transformation")
            st.dataframe(pd.DataFrame(steps), width="stretch", hide_index=True)
        else:
            st.info("Enter both a Source Word and a Target Word to compute edit distance.")

    # ---------------------------------------------------------
    # TAB 7: FUNCTIONS AND LIBRARIES USED
    # ---------------------------------------------------------
    with tab_learn:
        st.subheader("Functions and libraries used")

        entries = [
            # Reading input
            {
                "Task": "Reading input",
                "Library / module": "pandas",
                "Function / class": "read_csv() / DataFrame.dropna()",
                "Purpose": "Read uploaded .csv files into a DataFrame and drop missing values in the selected text column",
            },
            {
                "Task": "Reading input",
                "Library / module": "re",
                "Function / class": "split() / fullmatch()",
                "Purpose": "Split .txt files by blank lines into paragraphs and skip numeric-only values",
            },
            {
                "Task": "Reading input",
                "Library / module": "str",
                "Function / class": "splitlines() / strip() / lower() / endswith()",
                "Purpose": "Parse lines/text, check .txt/.csv extensions, and normalize case during loading",
            },
            {
                "Task": "Reading input",
                "Library / module": "app (user-defined)",
                "Function / class": "load_corpus_documents()",
                "Purpose": "Load default sample text, custom lines, or .txt/.csv uploads into documents_map",
            },
            # Pre-processing
            {
                "Task": "Pre-processing",
                "Library / module": "nltk.data",
                "Function / class": "find() / nltk.download()",
                "Purpose": "Check for and download required NLTK packages (punkt, punkt_tab, stopwords, wordnet, omw-1.4)",
            },
            {
                "Task": "Pre-processing",
                "Library / module": "str",
                "Function / class": "lower() / strip()",
                "Purpose": "Lowercase and trim document text and query terms prior to tokenization/normalization",
            },
            {
                "Task": "Pre-processing",
                "Library / module": "nltk.tokenize",
                "Function / class": "word_tokenize()",
                "Purpose": "Split lowercased document text into tokens",
            },
            {
                "Task": "Pre-processing",
                "Library / module": "re",
                "Function / class": "fullmatch(r'[a-z]+', ...) / sub()",
                "Purpose": "Keep strictly alphabetic words and strip non-alphabetic characters/noise",
            },
            {
                "Task": "Pre-processing",
                "Library / module": "nltk.corpus",
                "Function / class": "stopwords.words('english')",
                "Purpose": "Provide English stop words to remove when stop-word removal is enabled",
            },
            {
                "Task": "Pre-processing",
                "Library / module": "nltk.stem",
                "Function / class": "PorterStemmer.stem()",
                "Purpose": "Strip suffixes to produce word stems (e.g., 'queries' -> 'queri')",
            },
            {
                "Task": "Pre-processing",
                "Library / module": "nltk.stem",
                "Function / class": "WordNetLemmatizer.lemmatize()",
                "Purpose": "Lemmatize words to base dictionary forms using WordNet (e.g., 'queries' -> 'query')",
            },
            {
                "Task": "Pre-processing",
                "Library / module": "collections",
                "Function / class": "Counter()",
                "Purpose": "Count term occurrences per document",
            },
            {
                "Task": "Pre-processing",
                "Library / module": "app (user-defined)",
                "Function / class": "setup_nltk() / _apply_normalization() / preprocess_document() / normalize_query_term()",
                "Purpose": "Cache NLTK resources and run consistent preprocessing across documents and queries",
            },
            # Indexing & matrices
            {
                "Task": "Indexing & matrices",
                "Library / module": "collections",
                "Function / class": "Counter() / Counter.update()",
                "Purpose": "Compute document presence, document frequency, and total corpus term frequency",
            },
            {
                "Task": "Indexing & matrices",
                "Library / module": "pandas",
                "Function / class": "DataFrame.from_dict()",
                "Purpose": "Build the 0/1 Term-Document Incidence Matrix DataFrame",
            },
            {
                "Task": "Indexing & matrices",
                "Library / module": "app (user-defined)",
                "Function / class": "build_indices()",
                "Purpose": "Generate the incidence matrix, inverted index postings lists, and corpus frequencies",
            },
            # Boolean retrieval
            {
                "Task": "Boolean retrieval",
                "Library / module": "re",
                "Function / class": "findall()",
                "Purpose": "Tokenize boolean queries into parentheses, AND/OR/NOT operators, and search terms",
            },
            {
                "Task": "Boolean retrieval",
                "Library / module": "pandas",
                "Function / class": "DataFrame.loc[]",
                "Purpose": "Retrieve the incidence bit vector for normalized query terms",
            },
            {
                "Task": "Boolean retrieval",
                "Library / module": "set",
                "Function / class": "& / | / -",
                "Purpose": "Perform AND (intersection), OR (union), and NOT (set difference) on document sets",
            },
            {
                "Task": "Boolean retrieval",
                "Library / module": "app (user-defined)",
                "Function / class": "_apply_boolean_op() / evaluate_boolean_query()",
                "Purpose": "Evaluate queries with NOT > AND > OR precedence, look up postings, and return matches",
            },
            # Permuterm index
            {
                "Task": "Permuterm index",
                "Library / module": "re",
                "Function / class": "sub() / escape() / fullmatch()",
                "Purpose": "Sanitize input words and match multi-wildcard patterns using regex fallback",
            },
            {
                "Task": "Permuterm index",
                "Library / module": "str",
                "Function / class": "split() / startswith() / strip() / lower()",
                "Purpose": "Split wildcard patterns on '*', check rotated key prefixes, and normalize inputs",
            },
            {
                "Task": "Permuterm index",
                "Library / module": "app (user-defined)",
                "Function / class": "generate_permuterm_rotations() / build_permuterm_table() / match_wildcard_terms()",
                "Purpose": "Create '$' rotations, build sorted permuterm entries, and resolve '*' wildcard queries",
            },
            # Edit distance
            {
                "Task": "Edit distance",
                "Library / module": "nltk.metrics.distance",
                "Function / class": "edit_distance()",
                "Purpose": "Compute edit distance with configurable substitution_cost and optional transpositions",
            },
            {
                "Task": "Edit distance",
                "Library / module": "app (user-defined)",
                "Function / class": "compute_edit_distance() / interpret_edit_distance()",
                "Purpose": "Compute distance, build the character step trace, and explain the score",
            },
            # GUI
            {
                "Task": "GUI",
                "Library / module": "streamlit",
                "Function / class": "cache_resource, session_state, set_page_config(), sidebar, radio(), file_uploader(), toggle(), tabs(), dataframe(), metric()",
                "Purpose": "Cache resources, persist UI state, and build the Streamlit web UI, tabs, metrics, and tables",
            },
            {
                "Task": "GUI",
                "Library / module": "pandas",
                "Function / class": "DataFrame()",
                "Purpose": "Format rows into tables rendered in Streamlit",
            },
            {
                "Task": "GUI",
                "Library / module": "str",
                "Function / class": "replace()",
                "Purpose": "Flatten newlines in document text previews for cleaner display",
            },
            {
                "Task": "GUI",
                "Library / module": "typing",
                "Function / class": "Dict, List, Optional, Set, Tuple",
                "Purpose": "Provide static type annotations across functions in app.py",
            },
            {
                "Task": "GUI",
                "Library / module": "app (user-defined)",
                "Function / class": "main()",
                "Purpose": "Orchestrate corpus loading, preprocessing, indexing, queries, and UI tabs",
            },
        ]

        task_order = [
            "Boolean retrieval",
            "Edit distance",
            "GUI",
            "Indexing & matrices",
            "Permuterm index",
            "Pre-processing",
            "Reading input",
        ]
        task_options = ["Select all"] + task_order

        selected_tasks = st.multiselect(
            "Filter by task",
            options=task_options,
            default=[],
            placeholder="Choose options",
            key="fn_lib_task_filter",
        )

        if not selected_tasks or "Select all" in selected_tasks:
            filtered_entries = entries
        else:
            filtered_entries = [row for row in entries if row["Task"] in selected_tasks]

        st.dataframe(pd.DataFrame(filtered_entries), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()