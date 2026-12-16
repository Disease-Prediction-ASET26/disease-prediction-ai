from __future__ import annotations

from .parser import (
    ClinicalBertExtractor,
    KeywordNegationDetector,
    NegspacyNegationDetector,
    SemanticEntityLinker,
    SymptomParser,
)

TEST_TEXT = (
    "I have been dealing with a skin rash and sneezing, "
    "but I have no headache and no fever."
)


def build_parser() -> SymptomParser:
    extractor = ClinicalBertExtractor()

    negation: NegspacyNegationDetector | KeywordNegationDetector
    try:
        import negspacy  # noqa: F401
        import spacy  # noqa: F401

        negation = NegspacyNegationDetector()
    except ImportError:
        print("[info] negspacy/spaCy not found -> using KeywordNegationDetector")
        negation = KeywordNegationDetector()

    linker = SemanticEntityLinker()
    return SymptomParser(extractor, negation, linker)


def main() -> None:
    parser = build_parser()
    result = parser.parse(TEST_TEXT)

    # This demo runs beside the normal application logs in some environments.
    # Report aggregate pipeline health only; never print text or extracted
    # clinical concepts that a caller might later replace with real input.
    print("Parser demonstration completed.")
    print(f"  extracted_entity_count: {len(result.entities)}")
    print(f"  linked_entity_count: {len(result.linked)}")
    print(f"  feature_vector_length: {len(result.feature_vector)}")
    print(
        f"  active_feature_count: {sum(bool(weight) for weight in result.feature_vector)}"
    )


if __name__ == "__main__":
    main()
