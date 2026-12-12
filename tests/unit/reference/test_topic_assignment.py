"""The logic of the assignment of theses to OpenAlex topics (T25, second slice, D17, U5, R7):
how a topic becomes a proposal and a vector, which topics a thesis is nearest to, the subfields
of each program, the review sample, and the privacy check of the tracked records. No model, no
file and no network: the stand-in encoder of the app's tests."""

import json
import random
from typing import Any

import numpy as np
import pytest
from assignment_fakes import (
    FakeEncoder,
    proposal_encoder,
    synthetic_topics,
    topic_record,
)

from thematic_redundancy.app.query import Proposal, represent
from thematic_redundancy.gaps.results_store import PrivacyError
from thematic_redundancy.reference.topic_assignment import (
    AssignmentRow,
    OpenAlexTopic,
    SubfieldRow,
    TopicsError,
    assign,
    check_tracked,
    nearest_topics,
    read_topics,
    represent_topics,
    review_sample,
    subfield_rows,
    topic_proposal,
)


def encoded(records: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode()


def topics_of(records: list[dict[str, Any]] | None = None) -> tuple[OpenAlexTopic, ...]:
    return read_topics(encoded(synthetic_topics() if records is None else records))


# --- Reading the topics -----------------------------------------------------------------------


def test_the_topics_are_read_in_the_order_of_their_numbers_with_their_taxonomy() -> None:
    topics = topics_of()

    assert [topic.number for topic in topics] == [90001, 90002, 90004, 90010]
    first = topics[0]
    assert first == OpenAlexTopic(
        topic_id="https://openalex.org/T90001",
        number=90001,
        name="Mantenimiento de planta",
        description="equipo falla preventivo mantenimiento planta",
        subfield_id="https://openalex.org/subfields/2200",
        subfield_name="Ingeniería industrial",
        field_name="Ingeniería",
        domain_name="Ciencias físicas",
    )


def test_an_empty_download_has_no_topics_to_assign() -> None:
    with pytest.raises(TopicsError, match="no topics"):
        read_topics(b"")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda record: record.update(display_name="  "), "display_name"),
        (lambda record: record.update(description=None), "description"),
        (lambda record: record.update(description=""), "description"),
        (lambda record: record.pop("subfield"), "subfield"),
        (lambda record: record["field"].update(display_name=""), "field"),
        (lambda record: record["domain"].pop("display_name"), "domain"),
        (lambda record: record.update(id="https://openalex.org/sin-numero"), "number"),
    ],
    ids=[
        "blank-name",
        "no-description",
        "blank-description",
        "no-subfield",
        "blank-field",
        "no-domain-name",
        "id-without-number",
    ],
)
def test_a_topic_that_cannot_be_represented_or_placed_is_refused_naming_it(
    change: Any, message: str
) -> None:
    records = synthetic_topics()
    change(records[2])

    with pytest.raises(TopicsError, match=message) as caught:
        read_topics(encoded(records))

    assert "line 3" in str(caught.value)


def test_a_repeated_topic_id_and_a_damaged_line_are_refused() -> None:
    records = synthetic_topics()
    records.append(topic_record(90001, "Otro", "otra descripción"))

    with pytest.raises(TopicsError, match="appears twice"):
        read_topics(encoded(records))
    with pytest.raises(TopicsError, match="line 2"):
        read_topics(encoded(records[:1]) + b"{no es json\n")


# --- Representing a topic as the app represents a typed proposal -------------------------------


def test_a_topic_is_a_proposal_of_its_name_and_its_description_with_no_objectives() -> None:
    topic = topics_of()[0]

    assert topic_proposal(topic) == Proposal(
        title="Mantenimiento de planta",
        abstract="equipo falla preventivo mantenimiento planta",
        objectives="",
    )


def test_representing_the_topics_in_blocks_equals_representing_each_as_a_proposal() -> None:
    topics = topics_of()
    encoder = proposal_encoder()
    FakeEncoder.texts.clear()
    expected = np.stack([represent(topic_proposal(topic), encoder) for topic in topics])
    texts_of_each = list(FakeEncoder.texts)
    FakeEncoder.texts.clear()
    reported: list[str] = []

    batch = represent_topics(topics, encoder, block_size=3, report=reported.append)

    assert batch.shape == expected.shape == (4, 8)
    np.testing.assert_allclose(batch, expected, rtol=0, atol=1e-12)
    assert FakeEncoder.texts == texts_of_each
    assert len(reported) == 2  # two blocks: 3 topics, then 1
    assert "4 of 4" in reported[-1]


def test_the_representation_does_not_depend_on_the_size_of_the_blocks() -> None:
    topics = topics_of()
    encoder = proposal_encoder()

    one_block = represent_topics(topics, encoder, block_size=100, report=lambda line: None)
    single = represent_topics(topics, encoder, block_size=1, report=lambda line: None)

    np.testing.assert_allclose(single, one_block, rtol=0, atol=1e-12)


def test_the_keywords_of_a_topic_do_not_change_its_vector() -> None:
    records = synthetic_topics()
    plain = represent_topics(topics_of(records), proposal_encoder(), block_size=8, report=print)
    records[0]["keywords"] = ["logística", "inventario", "demanda"]
    again = represent_topics(topics_of(records), proposal_encoder(), block_size=8, report=print)

    np.testing.assert_array_equal(again, plain)


# --- The nearest topics of each thesis ---------------------------------------------------------


def test_each_thesis_gets_its_nearest_topics_best_first_with_ties_to_the_lower_topic() -> None:
    topics = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    theses = np.array([[2.0, 0.0], [0.0, 3.0]])

    found = nearest_topics(theses, topics, k=3)

    assert [[neighbor.index for neighbor in row] for row in found] == [[0, 2, 3], [1, 3, 0]]
    assert found[0][0].score == pytest.approx(1.0)
    assert found[0][2].score == pytest.approx(1 / np.sqrt(2))
    assert found[1][1].score == pytest.approx(1 / np.sqrt(2))


def test_asking_for_more_topics_than_there_are_is_refused() -> None:
    with pytest.raises(ValueError, match="top_k"):
        nearest_topics(np.eye(2), np.eye(2), k=3)


def test_assignment_rows_carry_the_thesis_the_rank_and_the_topic() -> None:
    topics = topics_of()
    neighbors = nearest_topics(np.array([[1.0, 0, 0, 0, 0, 0, 0, 0]]), np.eye(8)[:4], k=2)

    rows = assign(("DOC-aaaaaaaa",), {"DOC-aaaaaaaa": "sistemas"}, topics, neighbors)

    assert [row.model_dump() | {"cosine": round(row.cosine, 12)} for row in rows] == [
        {
            "doc_code": "DOC-aaaaaaaa",
            "program": "sistemas",
            "rank": 1,
            "topic_id": "https://openalex.org/T90001",
            "topic_name": "Mantenimiento de planta",
            "subfield_id": "https://openalex.org/subfields/2200",
            "subfield_name": "Ingeniería industrial",
            "field_name": "Ingeniería",
            "domain_name": "Ciencias físicas",
            "cosine": 1.0,
        },
        {
            "doc_code": "DOC-aaaaaaaa",
            "program": "sistemas",
            "rank": 2,
            "topic_id": "https://openalex.org/T90002",
            "topic_name": "Logística de almacén",
            "subfield_id": "https://openalex.org/subfields/2200",
            "subfield_name": "Ingeniería industrial",
            "field_name": "Ingeniería",
            "domain_name": "Ciencias físicas",
            "cosine": 0.0,
        },
    ]


# --- The subfields of each program -------------------------------------------------------------

PROGRAMS = (("industrial", "Ingeniería Industrial"), ("sistemas", "Ingeniería de Sistemas"))


def rank_one(code: str, program: str, topic: OpenAlexTopic) -> AssignmentRow:
    neighbors = nearest_topics(np.ones((1, 2)), np.ones((1, 2)), k=1)
    (row,) = assign((code,), {code: program}, (topic,), neighbors)
    return row


def test_a_program_lists_the_subfields_of_its_rank_one_topics_with_counts_and_shares() -> None:
    maintenance, logistics, equipment, learning = topics_of()
    rows = [
        rank_one("DOC-00000001", "industrial", maintenance),
        rank_one("DOC-00000002", "industrial", logistics),  # the same subfield as maintenance
        rank_one("DOC-00000003", "industrial", learning),
        rank_one("DOC-00000004", "industrial", equipment),
        rank_one("DOC-00000005", "industrial", equipment),
        rank_one("DOC-00000006", "sistemas", learning),
    ]
    # A rank 2 row never counts toward a subfield.
    rows.append(rows[0].model_copy(update={"rank": 2, "topic_id": learning.topic_id}))

    found = subfield_rows(rows, PROGRAMS)

    assert found == (
        SubfieldRow(
            program="industrial",
            program_name="Ingeniería Industrial",
            subfield_id="https://openalex.org/subfields/2200",
            subfield_name="Ingeniería industrial",
            field_name="Ingeniería",
            domain_name="Ciencias físicas",
            theses=2,
            program_theses=5,
            share=0.4,
        ),
        SubfieldRow(
            program="industrial",
            program_name="Ingeniería Industrial",
            subfield_id="https://openalex.org/subfields/2210",
            subfield_name="Ingeniería mecánica",
            field_name="Ingeniería",
            domain_name="Ciencias físicas",
            theses=2,
            program_theses=5,
            share=0.4,
        ),
        SubfieldRow(
            program="industrial",
            program_name="Ingeniería Industrial",
            subfield_id="https://openalex.org/subfields/3300",
            subfield_name="Educación",
            field_name="Ciencias sociales",
            domain_name="Ciencias sociales",
            theses=1,
            program_theses=5,
            share=0.2,
        ),
        SubfieldRow(
            program="sistemas",
            program_name="Ingeniería de Sistemas",
            subfield_id="https://openalex.org/subfields/3300",
            subfield_name="Educación",
            field_name="Ciencias sociales",
            domain_name="Ciencias sociales",
            theses=1,
            program_theses=1,
            share=1.0,
        ),
    )


def test_subfield_ids_are_ordered_by_number_not_as_text() -> None:
    topics = topics_of(
        [
            topic_record(1, "Uno", "uno", subfield_number=900, subfield_name="Nueve cientos"),
            topic_record(2, "Dos", "dos", subfield_number=1000, subfield_name="Mil"),
        ]
    )
    rows = [rank_one("DOC-00000001", "industrial", topic) for topic in topics]

    found = subfield_rows(rows, PROGRAMS)

    assert [row.subfield_name for row in found] == ["Nueve cientos", "Mil"]


def test_a_program_the_theses_do_not_name_is_left_out_and_an_unknown_program_is_refused() -> None:
    topic = topics_of()[0]
    only_sistemas = [rank_one("DOC-00000001", "sistemas", topic)]

    assert {row.program for row in subfield_rows(only_sistemas, PROGRAMS)} == {"sistemas"}
    with pytest.raises(ValueError, match="program 'mecanica'"):
        subfield_rows([rank_one("DOC-00000002", "mecanica", topic)], PROGRAMS)


# --- The review sample -------------------------------------------------------------------------


def many_rows(program: str, count: int, *, first: int = 0) -> list[AssignmentRow]:
    topic = topics_of()[0]
    return [rank_one(f"DOC-{first + number:08x}", program, topic) for number in range(count)]


def test_each_program_draws_its_theses_with_a_generator_seeded_by_the_seed_and_the_program() -> (
    None
):
    rows = many_rows("industrial", 10) + many_rows("sistemas", 8, first=100)

    drawn = review_sample(rows, ("industrial", "sistemas"), per_program=3, seed=20261211)

    codes = sorted(f"DOC-{number:08x}" for number in range(10))
    expected_industrial = random.Random("20261211:industrial").sample(codes, 3)
    other = sorted(f"DOC-{100 + number:08x}" for number in range(8))
    expected_sistemas = random.Random("20261211:sistemas").sample(other, 3)
    assert [row.doc_code for row in drawn[:3]] == sorted(expected_industrial)
    assert [row.doc_code for row in drawn[3:]] == sorted(expected_sistemas)
    assert [row.program for row in drawn] == ["industrial"] * 3 + ["sistemas"] * 3
    assert all(row.rank == 1 for row in drawn)


def test_the_sample_repeats_exactly_and_changes_with_the_seed() -> None:
    rows = many_rows("industrial", 30)

    first = review_sample(rows, ("industrial",), per_program=5, seed=1)
    again = review_sample(list(reversed(rows)), ("industrial",), per_program=5, seed=1)
    other = review_sample(rows, ("industrial",), per_program=5, seed=2)

    assert first == again
    assert len({row.doc_code for row in first}) == 5  # no thesis twice
    assert first != other


def test_a_sample_does_not_depend_on_the_other_programs() -> None:
    industrial = many_rows("industrial", 12)
    alone = review_sample(industrial, ("industrial",), per_program=4, seed=9)
    with_others = review_sample(
        industrial + many_rows("sistemas", 7, first=50),
        ("sistemas", "industrial"),
        per_program=4,
        seed=9,
    )

    assert [row for row in with_others if row.program == "industrial"] == list(alone)


def test_a_program_with_fewer_theses_than_the_sample_gives_them_all() -> None:
    rows = many_rows("industrial", 2) + many_rows("sistemas", 5, first=10)

    drawn = review_sample(rows, ("industrial", "sistemas"), per_program=4, seed=3)

    assert [row.program for row in drawn].count("industrial") == 2
    assert [row.program for row in drawn].count("sistemas") == 4


def test_only_rank_one_rows_are_sampled() -> None:
    rows = many_rows("industrial", 3)
    rows += [row.model_copy(update={"rank": 2}) for row in rows]

    drawn = review_sample(rows, ("industrial",), per_program=10, seed=3)

    assert [row.rank for row in drawn] == [1, 1, 1]


# --- The privacy check of the tracked records --------------------------------------------------


def test_a_tracked_text_that_holds_a_string_of_the_snapshot_is_refused_without_naming_it() -> None:
    contents = {"summary.md": "Subfield: Una frase larga que es el título de una tesis.\n"}

    with pytest.raises(PrivacyError) as caught:
        check_tracked(contents, frozenset({"una frase larga que es el título de una tesis"}), ())

    assert "summary.md (1)" in str(caught.value)
    assert "frase larga" not in str(caught.value)


def test_a_tracked_text_that_holds_a_doc_code_is_refused() -> None:
    contents = {"subfields_by_program.parquet": '{"subfield_name": "ver DOC-1a2b3c4d"}'}

    with pytest.raises(PrivacyError, match=r"subfields_by_program.parquet \(1\)"):
        check_tracked(contents, frozenset(), ("DOC-1a2b3c4d", "DOC-00000000"))


def test_clean_tracked_texts_pass() -> None:
    check_tracked({"summary.md": "Educación, Ingeniería"}, frozenset({"otra tesis"}), ("DOC-1",))
