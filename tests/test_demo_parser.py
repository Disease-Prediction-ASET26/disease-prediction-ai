from __future__ import annotations

from types import SimpleNamespace

from prediction_service import demo_parser


def test_demo_prints_aggregate_summary_without_text_or_clinical_terms(
    monkeypatch, capsys
):
    private_text = "Rash and sneezing for Alice Example"
    result = SimpleNamespace(
        raw_text=private_text,
        entities=[SimpleNamespace(text="rash"), SimpleNamespace(text="sneezing")],
        linked=[SimpleNamespace(source_text="rash", canonical_symptom="skin_rash")],
        feature_vector=[0, 3, 0, 4],
        active_symptoms=lambda: ["skin_rash", "continuous_sneezing"],
        to_symptom_entries=lambda: [object()],
    )
    monkeypatch.setattr(
        demo_parser,
        "build_parser",
        lambda: SimpleNamespace(parse=lambda _text: result),
    )

    demo_parser.main()

    output = capsys.readouterr().out
    assert "Parser demonstration completed." in output
    assert "extracted_entity_count: 2" in output
    assert "linked_entity_count: 1" in output
    assert "feature_vector_length: 4" in output
    assert "active_feature_count: 2" in output
    for private_value in (
        private_text,
        "Alice Example",
        "rash",
        "sneezing",
        "skin_rash",
        "continuous_sneezing",
    ):
        assert private_value not in output
