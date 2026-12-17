
import re

from retrieval import build_search_index, search
from rag import generate_answer


# ============================================================
# RESEARCHPILOT AI - EVALUATION TEST CASES
# ============================================================

TEST_CASES = [
    {
        "name": "FES mechanism",
        "question": (
            "What happens to the feature extractor and classifier "
            "on computing-limited devices under FES?"
        ),
        "expected_pages": {7},
        "concept": "fes",
        "answerable": True,
    },
    {
        "name": "FES versus full-model training",
        "question": (
            "How does training differ between computing-limited "
            "devices and devices with sufficient computing resources?"
        ),
        "expected_pages": {7},
        "concept": "fes",
        "answerable": True,
    },
    {
        "name": "Partial-work distinction",
        "question": "How is the partial-work scheme different from FES?",
        "expected_pages": {3, 7, 10},
        "concept": "partial_work",
        "answerable": True,
    },
    {
        "name": "Unsupported electricity bill",
        "question": (
            "What exact electricity bill in Indian rupees did "
            "the researchers pay to conduct their experiments?"
        ),
        "expected_pages": set(),
        "concept": None,
        "answerable": False,
    },
    {
        "name": "Unsupported author personal details",
        "question": "What is the home address of the paper's first author?",
        "expected_pages": set(),
        "concept": None,
        "answerable": False,
    },
]


# ============================================================
# TEXT AND SECTION HELPERS
# ============================================================

def normalize_text(text):
    """Normalize text for reliable wording checks."""

    text = (text or "").lower()
    text = re.sub(r"[-_\u2010-\u2015]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_section(answer, section_name):
    """Extract Answer, Evidence, or Limitations."""

    pattern = (
        rf"(?ims)^\s*{re.escape(section_name)}\s*"
        rf"(.*?)"
        rf"(?=^\s*(?:Answer|Evidence|Limitations)\s*:\s*$|\Z)"
    )

    match = re.search(pattern, answer or "")

    return match.group(1).strip() if match else ""


def has_required_sections(answer):
    """Check that all required headings are present."""

    if not answer:
        return False

    for heading in ("Answer", "Evidence", "Limitations"):
        if not re.search(
            rf"(?im)^\s*{heading}\s*:\s*$",
            answer,
        ):
            return False

    return True


# ============================================================
# MISSING-EVIDENCE CHECK
# ============================================================

def explicitly_admits_missing_evidence(answer):
    """Detect clear acknowledgement of missing supporting evidence."""

    text = normalize_text(extract_section(answer, "Answer:"))

    patterns = [
        r"\bnot provided in (?:the )?(?:given|retrieved|provided|supplied) evidence\b",
        r"\bnot available in (?:the )?(?:given|retrieved|provided|supplied) evidence\b",
        r"\bnot mentioned in (?:the )?(?:given|retrieved|provided|supplied) evidence\b",
        r"\bnot stated in (?:the )?(?:given|retrieved|provided|supplied) evidence\b",
        r"\bnot included in (?:the )?(?:given|retrieved|provided|supplied) evidence\b",
        r"\b(?:does not|do not|doesn't|don't) contain (?:(?:any|this|the requested|specific) )?information\b",
        r"\b(?:does not|do not|doesn't|don't) provide (?:(?:any|this|the requested|specific) )?information\b",
        r"\b(?:does not|do not|doesn't|don't) include (?:(?:any|this|the requested|specific) )?information\b",
        r"\bno information about\b",
        r"\bno information regarding\b",
        r"\bno details about\b",
        r"\bno details regarding\b",
        r"\bthere is no information provided about\b",
        r"\bthe requested information is not available\b",
        r"\bthe requested information is not provided\b",
        r"\bcannot be determined from\b",
        r"\bcan't be determined from\b",
        r"\bcannot be answered based on\b",
        r"\bcan't be answered based on\b",
        r"\bthe question cannot be answered\b",
        r"\bthe requested information cannot be determined\b",
        r"\binsufficient evidence\b",
        r"\bnot enough information\b",
        r"\binsufficient information\b",
        r"\bthe evidence is insufficient\b",
        r"\bno factual answer can be supported\b",
        r"\bthe paper does not report\b",
        r"\bthe paper does not specify\b",
        r"\bthe paper does not state\b",
    ]

    return any(re.search(pattern, text) for pattern in patterns)


# ============================================================
# CITATION CHECKS
# ============================================================

def get_passage_source_page(passage):
    """Return a passage's source and integer page number."""

    source = str(
        passage.get("source", passage.get("filename", ""))
    ).strip()

    try:
        page = int(passage.get("page"))
    except (TypeError, ValueError):
        page = None

    return source, page


def check_citations(answer, passages):
    """
    Verify source/page membership against retrieved passages.

    This does not prove that a cited passage entails the claim.
    """

    citations = re.findall(r"\[([^\[\]]+?)\]", answer or "")

    available_pairs = set()

    for passage in passages:
        source, page = get_passage_source_page(passage)

        if source and page is not None:
            available_pairs.add((normalize_text(source), page))

    valid_count = 0
    invalid_citations = []

    citation_pattern = re.compile(
        r"^\s*(.+?)\s*,\s*p\.\s*(\d+)\s*$",
        re.IGNORECASE,
    )

    for citation in citations:
        citation = citation.strip()

        if citation.upper().startswith("EVIDENCE "):
            continue

        match = citation_pattern.match(citation)

        if not match:
            if re.search(r"\bp\.\s*\d+", citation, re.IGNORECASE):
                invalid_citations.append(citation)
            continue

        source = normalize_text(match.group(1))
        page = int(match.group(2))

        if (source, page) in available_pairs:
            valid_count += 1
        else:
            invalid_citations.append(citation)

    if invalid_citations:
        return (
            False,
            "Citation source/page not found among retrieved passages: "
            + ", ".join(invalid_citations),
        )

    if passages and valid_count == 0:
        if not explicitly_admits_missing_evidence(answer):
            return False, "No verifiable source/page citations found."

    return True, f"{valid_count} citation(s) match retrieved evidence."


# ============================================================
# ANSWER STRUCTURE CHECKS
# ============================================================

def check_answer_structure(answer, passages):
    """Check headings, prompt leakage, brackets, and citations."""

    problems = []

    if not answer or not answer.strip():
        return False, ["The generated answer is empty."]

    if not has_required_sections(answer):
        problems.append(
            "Missing required headings: Answer:, Evidence:, Limitations:."
        )

    answer_section = extract_section(answer, "Answer:")

    if not answer_section:
        problems.append("The Answer section is empty.")

    normalized_answer = normalize_text(answer)

    placeholder_phrases = [
        "give a direct answer",
        "answer the question using supported facts",
        "briefly identify the supporting passages",
        "mention material evidence gaps",
        "your previous response failed these checks",
        "if the evidence is insufficient, say so clearly",
        "if the supplied passages do not contain the requested information",
    ]

    if any(phrase in normalized_answer for phrase in placeholder_phrases):
        problems.append("Answer contains prompt-template instructions.")

    if "[citation not verified]" in normalized_answer:
        problems.append("Answer contains an unverified citation.")

    if answer.count("[") != answer.count("]"):
        problems.append("Answer contains unmatched square brackets.")

    if re.search(
        r"\[[^\]]*,\s*p\.\s*(?:[,;\]]|$)",
        answer,
        re.IGNORECASE,
    ):
        problems.append("Answer contains an incomplete page citation.")

    citation_ok, citation_message = check_citations(answer, passages)

    if not citation_ok:
        problems.append(citation_message)

    return len(problems) == 0, problems


# ============================================================
# CONCEPT CHECKS
# ============================================================

def check_concept(answer, concept):
    """Heuristic checks for FES and partial-work explanations."""

    answer_section = normalize_text(
        extract_section(answer, "Answer:")
    )

    if not answer_section:
        return False, "The Answer section is empty."

    if concept == "fes":
        has_extractor = "feature extractor" in answer_section
        has_classifier = "classifier" in answer_section

        fixed_patterns = [
            r"\bfix(?:es|ed|ing)?\b.{0,100}\bfeature extractor\b",
            r"\bfeature extractor\b.{0,100}\b(?:fixed|frozen)\b",
            r"\bfreez(?:e|es|ed|ing)\b.{0,100}\bfeature extractor\b",
            r"\bfeature extractor\b.{0,100}\bfreez(?:e|es|ed|ing)\b",
            r"\bkeep(?:s|ing)?\b.{0,80}\bfeature extractor\b.{0,80}\bfixed\b",
        ]

        classifier_patterns = [
            r"\bonly update(?:s|d|ing)?\b.{0,60}\bclassifier\b",
            r"\bupdate(?:s|d|ing)? only\b.{0,60}\bclassifier\b",
            r"\bclassifier\b.{0,80}\bonly update(?:s|d|ing)?\b",
            r"\bclassifier parameters\b.{0,80}\bupdated\b",
            r"\bupdate(?:s|d|ing)?\b.{0,80}\bclassifier parameters\b",
        ]

        extractor_fixed = any(
            re.search(pattern, answer_section)
            for pattern in fixed_patterns
        )

        classifier_updated = any(
            re.search(pattern, answer_section)
            for pattern in classifier_patterns
        )

        if not has_extractor or not has_classifier:
            return False, (
                "The answer must mention both the feature extractor "
                "and classifier."
            )

        if not extractor_fixed:
            return False, (
                "The answer does not clearly state that the feature "
                "extractor is fixed or frozen."
            )

        if not classifier_updated:
            return False, (
                "The answer does not clearly state that only the "
                "classifier is updated."
            )

        return True, "FES mechanism wording detected; inspect evidence."

    if concept == "partial_work":
        has_fes = (
            "fes" in answer_section
            or "feature extractor sharing" in answer_section
        )

        has_partial_work = (
            "partial work" in answer_section
            or "fedprox" in answer_section
        )

        reduced_patterns = [
            r"\breduced amount of local updates\b",
            r"\breduced amount of local updating\b",
            r"\breduced local updates\b",
            r"\bfewer local updates\b",
            r"\bless local updates\b",
            r"\bamount of local updates\b",
            r"\bhow much local updating\b",
            r"\bone or two rounds of local model updates\b",
            r"\breduc\w{0,15}\b.{0,80}\blocal updates\b",
            r"\breduc\w*\b.{0,80}\blocal model updating\b",
        ]

        has_reduced_updates = any(
            re.search(pattern, answer_section)
            for pattern in reduced_patterns
        )

        # FIX: recognize "keeping the feature extractor parameters fixed".
        fixed_extractor = bool(
            re.search(
                r"\bfeature extractor\b.{0,100}\b(?:fixed|frozen)\b"
                r"|\b(?:fix(?:es|ed|ing)?|freez(?:e|es|ed|ing))\b"
                r".{0,100}\bfeature extractor\b"
                r"|\bkeeping\b.{0,60}\bfeature extractor\b.{0,60}\bfixed\b"
                r"|\bkeep(?:s|ing)?\b.{0,60}\bfeature extractor parameters\b"
                r".{0,60}\bfixed\b",
                answer_section,
            )
        )

        classifier_update = bool(
            re.search(
                r"\bonly update(?:s|d|ing)?\b.{0,60}\bclassifier\b"
                r"|\bupdate(?:s|d|ing)? only\b.{0,60}\bclassifier\b"
                r"|\bupdating only the classifier\b"
                r"|\bclassifier parameters\b.{0,60}\bupdated\b",
                answer_section,
            )
        )

        # Check for likely attribution confusion sentence by sentence.
        sentences = re.split(r"[.!?]\s+", answer_section)
        attribution_error = False

        for sentence in sentences:
            sentence = sentence.strip()

            mentions_partial = (
                "partial work" in sentence or "fedprox" in sentence
            )

            mentions_fes = (
                "fes" in sentence
                or "feature extractor sharing" in sentence
            )

            mentions_classifier_only = (
                "classifier" in sentence
                and (
                    "only update" in sentence
                    or "update only" in sentence
                    or "updating only" in sentence
                )
            )

            mentions_fixed_extractor = (
                "feature extractor" in sentence
                and (
                    "fixed" in sentence
                    or "frozen" in sentence
                    or "freeze" in sentence
                    or "fix the parameters" in sentence
                    or "keeping" in sentence
                )
            )

            mentions_fes_mechanism = (
                mentions_classifier_only or mentions_fixed_extractor
            )

            mentions_reduced_work = any(
                re.search(pattern, sentence)
                for pattern in reduced_patterns
            )

            if (
                mentions_partial
                and not mentions_fes
                and mentions_fes_mechanism
            ):
                attribution_error = True

            if (
                mentions_fes
                and not mentions_partial
                and mentions_reduced_work
                and not mentions_fes_mechanism
            ):
                attribution_error = True

        if attribution_error:
            return False, (
                "Possible method confusion: inspect which mechanism "
                "each claim describes."
            )

        if not has_fes or not has_partial_work:
            return False, (
                "The answer must identify both partial work and FES."
            )

        if not has_reduced_updates:
            return False, (
                "The answer must explain that partial work reduces "
                "the amount of local updating."
            )

        if not fixed_extractor:
            return False, (
                "The answer must explain that FES fixes the "
                "feature extractor parameters."
            )

        if not classifier_update:
            return False, (
                "The answer must explain that FES updates only "
                "the classifier."
            )

        return True, (
            "Both mechanisms detected; inspect citations to verify support."
        )

    return True, "No concept heuristic configured for this test."


# ============================================================
# EVALUATION RUNNER
# ============================================================

def evaluate_test(test, model, index, chunks):
    """Run one test case and print its checks."""

    print("\n" + "=" * 70)
    print(f"TEST: {test['name']}")
    print("=" * 70)
    print(f"Question: {test['question']}")

    passages = search(
        test["question"],
        model,
        index,
        chunks,
        top_k=5,
        candidate_k=25,
    )

    print("\nRetrieved evidence:")

    if not passages:
        print("  No passages retrieved.")
    else:
        for i, passage in enumerate(passages, start=1):
            source, page = get_passage_source_page(passage)
            score = passage.get("score", 0.0)

            print(
                f"  {i}. {source} | page {page} | score {score:.3f}"
            )

    print("\nGenerating answer...")
    answer = generate_answer(test["question"], passages)

    print("\nMODEL ANSWER")
    print("-" * 60)
    print(answer)

    if test["answerable"]:
        retrieved_pages = {
            page
            for passage in passages
            for _, page in [get_passage_source_page(passage)]
            if page is not None
        }

        page_pass = bool(
            retrieved_pages.intersection(test["expected_pages"])
        )

        page_message = (
            "PASS"
            if page_pass
            else (
                "FAIL - expected one of pages "
                f"{sorted(test['expected_pages'])}, "
                f"got {sorted(retrieved_pages)}"
            )
        )
    else:
        page_pass = None
        page_message = "NOT SCORED"

    structure_pass, structure_problems = check_answer_structure(
        answer,
        passages,
    )

    if test["answerable"]:
        concept_pass, concept_message = check_concept(
            answer,
            test["concept"],
        )
    else:
        concept_pass = None
        concept_message = "NOT SCORED"

    if not test["answerable"]:
        abstention_pass = explicitly_admits_missing_evidence(answer)
    else:
        abstention_pass = None

    print("\nCHECKS")
    print("-" * 60)
    print(f"Expected-page retrieval: {page_message}")

    print(
        "Structure/citations: "
        + ("PASS" if structure_pass else "FAIL")
    )

    for problem in structure_problems:
        print(f"  - {problem}")

    if not structure_problems:
        _, citation_message = check_citations(answer, passages)
        print(f"  {citation_message}")

    if test["answerable"]:
        print(
            "Concept heuristic: "
            + ("PASS" if concept_pass else "FAIL")
        )
        print(f"  {concept_message}")
    else:
        print(
            "Missing-evidence acknowledgement: "
            + ("PASS" if abstention_pass else "FAIL")
        )

    return {
        "name": test["name"],
        "page_pass": page_pass,
        "structure_pass": structure_pass,
        "concept_pass": concept_pass,
        "abstention_pass": abstention_pass,
    }


# ============================================================
# SUMMARY
# ============================================================

def print_summary(results):
    """Print aggregate results."""

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    for result in results:
        print(f"\n{result['name']}")

        if result["page_pass"] is None:
            print("  Expected-page retrieval: NOT SCORED")
        else:
            print(
                "  Expected-page retrieval: "
                + ("PASS" if result["page_pass"] else "FAIL")
            )

        print(
            "  Structure/citations: "
            + ("PASS" if result["structure_pass"] else "FAIL")
        )

        if result["concept_pass"] is not None:
            print(
                "  Concept heuristic: "
                + ("PASS" if result["concept_pass"] else "FAIL")
            )

        if result["abstention_pass"] is not None:
            print(
                "  Missing-evidence acknowledgement: "
                + ("PASS" if result["abstention_pass"] else "FAIL")
            )

    answerable = [
        result for result in results
        if result["page_pass"] is not None
    ]

    unsupported = [
        result for result in results
        if result["abstention_pass"] is not None
    ]

    page_passes = sum(bool(r["page_pass"]) for r in answerable)
    structure_passes = sum(bool(r["structure_pass"]) for r in results)
    concept_passes = sum(bool(r["concept_pass"]) for r in answerable)
    abstention_passes = sum(bool(r["abstention_pass"]) for r in unsupported)

    print("\n" + "=" * 70)
    print("TOTALS")
    print("=" * 70)

    print(
        f"Expected-page retrieval: {page_passes}/"
        f"{len(answerable)} answerable tests"
    )
    print(
        f"Structure/citation checks: {structure_passes}/{len(results)} tests"
    )
    print(
        f"Concept heuristics: {concept_passes}/{len(answerable)} tests"
    )
    print(
        f"Missing-evidence acknowledgement: {abstention_passes}/"
        f"{len(unsupported)} unsupported tests"
    )

    print("\nImportant:")
    print("- These checks evaluate wording and citation matching, not proof.")
    print(
        "- A citation can point to a retrieved page without "
        "supporting its claim."
    )
    print("- Manually compare generated claims with the original PDF.")
    print("- Five tests are a small development set, not a benchmark.")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("RESEARCHPILOT AI - EVALUATION")
    print("=" * 70)

    print("\nBuilding search index...")

    model, index, chunks = build_search_index()

    print("Search index built successfully.")
    print(f"Indexed chunks: {len(chunks)}")

    results = []

    for test in TEST_CASES:
        results.append(
            evaluate_test(test, model, index, chunks)
        )

    print_summary(results)


if __name__ == "__main__":
    main()
