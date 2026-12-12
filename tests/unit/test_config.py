"""Behavior of the application configuration loader."""

import sys
from pathlib import Path
from typing import Any, get_args
from uuid import UUID

import pytest
import yaml
from pydantic import ValidationError

from thematic_redundancy.evaluation.coherence import UNITS
from thematic_redundancy.evaluation.stability import NOISE_HANDLINGS
from thematic_redundancy.redundancy.saturation import QUARTILE_BOUNDARIES
from thematic_redundancy.redundancy.threshold import F1_TIES, FINAL_TAUS
from thematic_redundancy.shared import config as config_module
from thematic_redundancy.shared.config import (
    AppConfig,
    KMeansConfig,
    PathsConfig,
    SnapshotConfig,
    load_config,
)
from thematic_redundancy.topic_map.assignment import PERCENTILE_METHODS, THRESHOLD_SCOPES

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"

SISTEMAS_COLLECTION = "695b14ab-e5b2-49b5-9edf-f709e883b73b"
"""Collection of the first declared program, ``sistemas``."""

MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MPNET = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


@pytest.fixture
def raw_default() -> dict[str, Any]:
    """Return the default configuration as plain YAML data, ready to be modified."""
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def load_text(tmp_path: Path, text: str) -> AppConfig:
    """Write ``text`` to a YAML file and load it through the public loader."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(text, encoding="utf-8")
    return load_config(config_path)


def load_variant(tmp_path: Path, data: dict[str, Any]) -> AppConfig:
    """Dump ``data`` as YAML and load it through the public loader."""
    return load_text(tmp_path, yaml.safe_dump(data, allow_unicode=True))


def set_value(data: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Replace the value at a dotted key such as ``"umap.n_neighbors"``."""
    *parents, leaf = dotted_key.split(".")
    node = data
    for parent in parents:
        node = node[parent]
    node[leaf] = value


def load_with_literal(
    tmp_path: Path, data: dict[str, Any], dotted_key: str, literal: str
) -> AppConfig:
    """Load ``data`` with the value at ``dotted_key`` written as the YAML text ``literal``.

    This reaches spellings that a dump does not produce, such as merge keys or plain
    scientific notation: the literal replaces a placeholder value in the dumped text.
    """
    placeholder = "LITERAL_VALUE_PLACEHOLDER"
    set_value(data, dotted_key, placeholder)
    text = yaml.safe_dump(data, allow_unicode=True)
    assert text.count(placeholder) == 1
    return load_text(tmp_path, text.replace(placeholder, literal))


def test_default_config_loads_with_the_declared_plan_values() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)

    assert config.paths.data_dir == Path("data")
    assert str(config.repository.base_url).rstrip("/") == "https://repositorio.ucsm.edu.pe"
    assert config.repository.faculty_community_uuid == UUID("3e706f8d-cba0-4d4a-8d51-dd317c3e7652")
    assert (config.repository.page_size, config.repository.max_retries) == (100, 3)
    assert config.repository.request_interval_seconds == 1.0
    assert (config.snapshot.year_start, config.snapshot.year_end) == (2021, 2026)
    assert config.snapshot.thesis_type == "tesis"
    assert [(program.key, program.collection_uuid) for program in config.snapshot.programs] == [
        ("sistemas", UUID(SISTEMAS_COLLECTION)),
        ("industrial", UUID("f0217548-ce48-4bae-b163-21b5e2504ef6")),
        ("electronica", UUID("a8bdd7c0-f1aa-4797-b04e-112e27f60da3")),
        ("mecanica", UUID("cf0ca97e-9b81-484d-a325-611b8a8d8223")),
        ("minas", UUID("9d9ecbe5-56c5-4cdf-81a3-b9a3736a47b3")),
    ]
    assert config.snapshot.programs[3].name == (
        "Ingeniería Mecánica, Mecánica-Eléctrica y Mecatrónica"
    )
    assert (config.ocr.languages, config.ocr.dpi) == ("spa+eng", 300)
    assert (config.extraction.min_text_chars, config.extraction.ocr_window_pages) == (50, 100)
    header_footer = config.extraction.header_footer
    assert (header_footer.edge_lines, header_footer.min_pages) == (3, 5)
    assert header_footer.min_share == pytest.approx(0.3)
    assert config.chunking.max_tokens == 128
    assert config.chunking.expected.model_dump() == {
        "snapshot_id": "20261002T224412Z",
        "documents": 744,
        "chunks": 5217,
        "title_chunks": 744,
        "body_chunks": 4473,
    }
    embedding = config.embedding
    assert embedding.models == (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    )
    assert (embedding.batch_size, embedding.device, embedding.threads) == (64, "cpu", 10)
    assert embedding.document_vector == "section_mean"
    assert embedding.sensitivity_cosine_threshold == pytest.approx(0.95)
    assert embedding.expected.model_dump() == {
        "snapshot_id": "20261002T224412Z",
        "documents": 744,
        "chunks": 5217,
    }
    tfidf = config.tfidf
    assert (tfidf.max_ngram, tfidf.min_df, tfidf.sublinear_tf) == (2, 2, True)
    assert tfidf.max_df == pytest.approx(1.0)
    assert tfidf.document_vector == "section_mean"
    assert tfidf.sensitivity_cosine_threshold == pytest.approx(0.95)
    assert tfidf.expected.model_dump() == {
        "snapshot_id": "20261002T224412Z",
        "documents": 744,
        "sections": 2216,
        "terms": 14308,
        "nonzeros": 98282,
    }
    assert (config.umap.n_neighbors, config.umap.n_components) == (15, 5)
    assert (config.umap.min_dist, config.umap.metric) == (0.0, "cosine")
    assert config.topic_map.projection.model_dump() == {
        "method": "umap",
        "n_neighbors": 15,
        "min_dist": 0.0,
        "metric": "cosine",
    }
    assert (config.kmeans.k_start, config.kmeans.k_stop, config.kmeans.k_step) == (8, 50, 2)
    assert config.hdbscan.min_cluster_sizes == (5, 10, 15, 20)
    assert config.seeds == (7, 13, 21, 42, 73)
    assert config.redundancy.cv_folds == 5
    assert config.redundancy.known_duplicates == (("DOC-1b29cde4", "DOC-b2303c69"),)
    assert config.recommender.top_k == 5
    assert config.recommender.mmr_lambda == pytest.approx(0.7)
    assert (config.recommender.neighbor_topics, config.recommender.nearby_gaps) == (3, 3)
    assert config.gaps.temporal_split_year == 2024
    assert config.gaps.temporal_min_count == 3
    assert config.gaps.bridge_max_docs == 1
    assert config.gaps.nearest_topics == 3
    assert config.gaps.stability_min_runs == 4
    assert config.gaps.npmi_floor_quantile == 0.25
    assert (config.gaps.min_affinity, config.gaps.present_min_count) == (1, 5)
    assert (config.gaps.present_min_share, config.gaps.rare_max_share) == (0.05, 0.0)
    assert (config.gaps.min_decline, config.gaps.stability_min_overlap) == (0.025, 0.5)
    objectives = config.objectives
    assert (objectives.general_max_chars, objectives.specific_max_chars) == (1200, 4000)
    assert objectives.min_chars == 40
    sample = objectives.verification_sample
    assert (sample.per_program, sample.seed) == (12, 20261007)
    assert sample.workbook_dir == Path("data/labels/objectives_check")
    fichas = config.fichas
    assert [(wrong.item_handle, wrong.pdf_of_handle) for wrong in fichas.wrong_pdfs] == [
        ("20.500.12920/11777", "20.500.12920/11776")
    ]
    assert fichas.expected.model_dump() == {
        "snapshot_id": "20261002T224412Z",
        "records": 766,
        "included": 744,
        "duplicates": 2,
        "non_thesis": 20,
        "objectives_extracted": 728,
        "metadata_only": 16,
    }


def test_the_experiment_declaration_loads_with_the_d30_values() -> None:
    # The grid itself (UMAP, the K sweep, the HDBSCAN sizes, the seeds) stays in its own blocks,
    # checked above; the experiment block holds what D30 adds to them.
    experiment = load_config(DEFAULT_CONFIG_PATH).experiment

    assert experiment.model_dump() == {
        "clustering_space": "umap",
        "kmeans": {"n_init": 10, "init": "k-means++"},
        "hdbscan": {"min_samples": None, "metric": "euclidean", "cluster_selection_method": "eom"},
        "baseline": {
            "representation": "tfidf",
            "algorithm": "kmeans",
            "space": "sparse_l2",
            "matched_k": True,
        },
        "k_choice": "max_seed_mean_silhouette",
        "mcs_choice": "max_seed_mean_silhouette_under_noise_cap",
        "ctfidf": {
            "vocabulary": "tfidf_terms",
            "counts": "raw_within_section",
            "weighting": "bertopic_0.17.4_defaults",
            "include_noise_class": True,
            "tie_order": "term_ascending",
        },
        "npmi": {
            "top_n": 10,
            "unit": "document",
            "window_size": None,
            "reference": "thesis_sections",
            "sensitivity": {"unit": "window", "window_size": 10},
            "absent_terms": "error",
        },
        "ari": {"noise_handling": "own_label", "sensitivity": "exclude_either"},
        "selection": {
            "gates": {"min_mean_ari": 0.65, "max_mean_noise_fraction": 0.3},
            "seeded_tie_tolerance": "max_seed_sd",
            "f1": {"bootstrap_resamples": 2000, "bootstrap_seed": 7, "interval": 0.95},
            "fallbacks": {"algorithm": "kmeans", "model": MINILM},
            "representative_run": "max_mean_ari_to_others",
        },
        "acceptance": {"stability_max_cv": 0.1},
    }


def test_the_npmi_units_and_ari_noise_handlings_are_those_of_the_metrics() -> None:
    # The shared configuration does not import the evaluation package, so it names the options
    # itself; they must stay the ones that the metrics accept.
    assert get_args(config_module.NpmiUnit) == UNITS
    assert get_args(config_module.AriNoiseHandling) == NOISE_HANDLINGS


def test_max_tokens_above_the_model_sequence_limit_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    raw_default["chunking"]["max_tokens"] = 256

    with pytest.raises(ValidationError, match="max_tokens"):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    "absolute_path",
    ["/srv/thesis-data", "C:/thesis-data", "C:\\thesis-data", "\\\\server\\share\\data"],
)
def test_absolute_paths_are_rejected(
    raw_default: dict[str, Any], tmp_path: Path, absolute_path: str
) -> None:
    raw_default["paths"]["data_dir"] = absolute_path

    with pytest.raises(ValidationError, match="data_dir"):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize("climbing_path", ["../outside", "data/../../x", "data\\..\\..\\x"])
def test_paths_with_parent_segments_are_rejected(
    raw_default: dict[str, Any], tmp_path: Path, climbing_path: str
) -> None:
    raw_default["paths"]["data_dir"] = climbing_path

    with pytest.raises(ValidationError, match="data_dir"):
        load_variant(tmp_path, raw_default)


def test_duplicate_seeds_are_rejected(raw_default: dict[str, Any], tmp_path: Path) -> None:
    raw_default["seeds"] = [7, 7, 21, 42, 73]

    with pytest.raises(ValidationError, match="seeds"):
        load_variant(tmp_path, raw_default)


def test_stability_min_runs_above_the_seed_count_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    raw_default["gaps"]["stability_min_runs"] = len(raw_default["seeds"]) + 1

    with pytest.raises(ValidationError, match="stability_min_runs"):
        load_variant(tmp_path, raw_default)


def test_the_labeling_block_declares_d34s_values() -> None:
    labeling = load_config(DEFAULT_CONFIG_PATH).labeling

    assert labeling.model_dump() == {
        "seed": 20261021,
        "sbert_high_per_model": 20,
        "tfidf_high": 20,
        "mid_range": 30,
        "random": 30,
        "top_share": 0.01,
        "mid_low": 0.90,
        "mid_high": 0.99,
        "stratum_floor": 2,
        "pilot_size": 10,
        "pilot_floor": 2,
        "records_dir": Path("data/labels/labeled_set"),
        "annotators": None,
    }


@pytest.mark.parametrize("annotators", [3, 4])
def test_the_number_of_annotators_is_3_or_4_once_the_user_confirms_it(
    raw_default: dict[str, Any], tmp_path: Path, annotators: int
) -> None:
    raw_default["labeling"]["annotators"] = annotators

    assert load_variant(tmp_path, raw_default).labeling.annotators == annotators


@pytest.mark.parametrize("annotators", [2, 5, 0, "3", 3.0, True])
def test_another_number_of_annotators_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path, annotators: Any
) -> None:
    raw_default["labeling"]["annotators"] = annotators

    with pytest.raises(ValidationError, match="labeling.annotators"):
        load_variant(tmp_path, raw_default)


def test_the_number_of_annotators_must_be_declared_even_while_unset(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    del raw_default["labeling"]["annotators"]

    with pytest.raises(ValidationError, match=r"labeling.annotators\s+Field required"):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"mid_low": 0.99}, "mid_low .* must be below labeling.mid_high"),
        ({"mid_low": 0.995}, "mid_low .* must be below labeling.mid_high"),
        ({"pilot_size": 7}, "cannot give each of the 4 pools labeling.pilot_floor"),
        ({"pilot_floor": 3}, "cannot give each of the 4 pools labeling.pilot_floor"),
        ({"stratum_floor": 4}, r"stratum_floor \(4\) over the 6 strata"),
        ({"tfidf_high": 11}, "exceeds the smallest stratified pool"),
        ({"records_dir": "results/labeled_set"}, "records_dir .* must lie inside paths.data_dir"),
        ({"records_dir": "labels"}, "records_dir .* must lie inside paths.data_dir"),
        ({"records_dir": "data/../results"}, "must not contain '..' segments"),
        ({"records_dir": "/srv/labels"}, "must be relative to the project root"),
    ],
)
def test_a_labeling_block_that_cannot_hold_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    raw_default["labeling"].update(changes)

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


def test_the_labeling_records_follow_a_custom_data_directory(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    raw_default["paths"]["data_dir"] = "corpus_data"
    raw_default["objectives"]["verification_sample"]["workbook_dir"] = "corpus_data/check"
    raw_default["labeling"]["records_dir"] = "corpus_data/pairs"

    labeling = load_variant(tmp_path, raw_default).labeling

    assert labeling.resolve_records_dir(tmp_path, Path("corpus_data")) == (
        tmp_path.resolve() / "corpus_data" / "pairs"
    )


def test_the_labeling_records_resolution_refuses_a_link_that_leaves_the_data_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As for the verification workbook: data/labels is made to lead to results/labels.
    project_root = tmp_path.resolve() / "project"
    linked = project_root / "data" / "labels"
    resolve = Path.resolve

    def resolve_through_a_link(path: Path, strict: bool = False) -> Path:
        resolved = resolve(path, strict)
        if resolved.is_relative_to(linked):
            return project_root / "results" / "labels" / resolved.relative_to(linked)
        return resolved

    monkeypatch.setattr(Path, "resolve", resolve_through_a_link)
    labeling = load_config(DEFAULT_CONFIG_PATH).labeling

    with pytest.raises(ValueError, match="records_dir resolves to .*, outside paths.data_dir"):
        labeling.resolve_records_dir(project_root, Path("data"))


def test_the_labeling_block_is_outside_the_experiment_declaration(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    declared = load_config(DEFAULT_CONFIG_PATH).experiment_declaration_sha256()
    raw_default["labeling"]["seed"] = 1

    assert load_variant(tmp_path, raw_default).experiment_declaration_sha256() == declared


def test_the_redundancy_block_declares_the_threshold_calibration() -> None:
    redundancy = load_config(DEFAULT_CONFIG_PATH).redundancy

    assert redundancy.model_dump() == {
        "cv_folds": 5,
        "cv_seed": 7,
        "cv_stratified": True,
        "f1_tie": "highest_tau",
        "final_tau": "all_pairs",
        "known_duplicates": (("DOC-1b29cde4", "DOC-b2303c69"),),
    }


def test_the_threshold_rules_are_those_of_the_calibration() -> None:
    # The shared configuration does not import the redundancy package, so it names the rules
    # itself; they must stay the ones that calibrate_threshold accepts.
    assert get_args(config_module.F1Tie) == F1_TIES
    assert get_args(config_module.FinalTau) == FINAL_TAUS


@pytest.mark.parametrize("key", ["cv_folds", "cv_seed", "cv_stratified", "f1_tie", "final_tau"])
def test_every_threshold_calibration_value_must_be_declared(
    raw_default: dict[str, Any], tmp_path: Path, key: str
) -> None:
    del raw_default["redundancy"][key]

    with pytest.raises(ValidationError, match=key):
        load_variant(tmp_path, raw_default)


def test_the_threshold_calibration_is_outside_the_experiment_declaration(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    declared = load_config(DEFAULT_CONFIG_PATH).experiment_declaration_sha256()
    raw_default["redundancy"].update(
        {"cv_seed": 8, "cv_stratified": False, "f1_tie": "lowest_tau", "final_tau": "fold_mean"}
    )

    assert load_variant(tmp_path, raw_default).experiment_declaration_sha256() == declared


def test_the_temporal_block_declares_t27s_values() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)

    assert config.temporal.model_dump() == {
        "split_year": 2025,
        "sample": {"seed": 20261027, "size": 40, "atypical": 10, "program_floor": 2},
    }


def test_the_proposal_block_declares_the_atypical_flag_confirmed_for_t23() -> None:
    proposal = load_config(DEFAULT_CONFIG_PATH).proposal

    assert proposal.model_dump() == {"atypical_scope": "global", "atypical_method": "linear"}


def test_the_atypical_options_are_those_of_the_assignment() -> None:
    # As for the NPMI units: the configuration names the options itself, and they must stay
    # the ones that the assignment accepts.
    assert get_args(config_module.AtypicalScope) == THRESHOLD_SCOPES
    assert get_args(config_module.PercentileMethod) == PERCENTILE_METHODS


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"split_year": 2021}, r"temporal.split_year \(2021\) must be after snapshot.year_start"),
        ({"split_year": 2020}, r"temporal.split_year \(2020\) must be after snapshot.year_start"),
        ({"split_year": 2027}, r"not after snapshot.year_end \(2026\)"),
        ({"sample": {"seed": 1, "size": 40, "atypical": 41, "program_floor": 0}}, "atypical"),
        (
            {"sample": {"seed": 1, "size": 40, "atypical": 10, "program_floor": 3}},
            r"program_floor \(3\) over the 5 programs exceeds the atypical quota \(10\)",
        ),
        (
            {"sample": {"seed": 1, "size": 18, "atypical": 10, "program_floor": 2}},
            r"program_floor \(2\) over the 5 programs exceeds the typical quota \(8\)",
        ),
    ],
)
def test_a_temporal_block_that_cannot_hold_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    raw_default["temporal"].update(changes)

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    "sample",
    [
        {"seed": 0, "size": 40, "atypical": 0, "program_floor": 8},
        {"seed": 0, "size": 10, "atypical": 10, "program_floor": 2},
        {"seed": 0, "size": 20, "atypical": 10, "program_floor": 2},
    ],
    ids=["no-atypical-quota", "no-typical-quota", "floors-filling-both-pools"],
)
def test_an_empty_pool_needs_no_floor_and_floors_may_fill_a_pool(
    raw_default: dict[str, Any], tmp_path: Path, sample: dict[str, int]
) -> None:
    raw_default["temporal"]["sample"] = sample

    assert load_variant(tmp_path, raw_default).temporal.sample.model_dump() == sample


def test_the_temporal_and_proposal_blocks_are_outside_the_experiment_declaration(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    declared = load_config(DEFAULT_CONFIG_PATH).experiment_declaration_sha256()
    raw_default["temporal"]["split_year"] = 2024
    raw_default["temporal"]["sample"]["seed"] = 1
    raw_default["proposal"]["atypical_scope"] = "per_topic"

    assert load_variant(tmp_path, raw_default).experiment_declaration_sha256() == declared


def test_the_temporal_split_year_leaves_the_gap_rules_split_year_alone(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    # Two different splits: gap rule (d) compares 2021-2023 with 2024-2026 (T24), the temporal
    # evaluation fits 2021-2024 and assigns 2025-2026 (O04).
    raw_default["temporal"]["split_year"] = 2022

    config = load_variant(tmp_path, raw_default)

    assert (config.gaps.temporal_split_year, config.temporal.split_year) == (2024, 2022)


def test_the_expert_samples_block_declares_t31s_defaults() -> None:
    samples = load_config(DEFAULT_CONFIG_PATH).expert_samples

    assert samples.model_dump() == {
        "seed": 20261031,
        "assignments_per_program": 2,
        "group_examples": 3,
        "queries_per_program": 1,
        "ranking_size": 5,
        "topics": 6,
        "topic_examples": 5,
        "gaps_per_rule": 2,
        "gap_examples": 3,
        "terms": 10,
        "saturation_method": "linear",
        "saturation_boundary": "lower",
    }


def test_the_saturation_boundaries_are_those_of_the_quartiles() -> None:
    assert get_args(config_module.QuartileBoundary) == QUARTILE_BOUNDARIES


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"assignments_per_program": 1, "queries_per_program": 2},
            r"expert_samples.queries_per_program \(2\) must not exceed "
            r"expert_samples.assignments_per_program \(1\)",
        ),
    ],
)
def test_an_expert_samples_block_that_cannot_hold_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    raw_default["expert_samples"].update(changes)

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


def test_queries_may_take_every_assignment(raw_default: dict[str, Any], tmp_path: Path) -> None:
    raw_default["expert_samples"].update({"assignments_per_program": 3, "queries_per_program": 3})

    samples = load_variant(tmp_path, raw_default).expert_samples

    assert (samples.assignments_per_program, samples.queries_per_program) == (3, 3)


def test_the_samples_terms_leave_the_npmi_top_n_free(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    # The samples show a topic's first terms, or all it keeps when fewer: no cross-check, so a
    # top_n below the samples' terms still loads, as it did before the block existed.
    set_value(raw_default, "experiment.npmi.top_n", 2)

    config = load_variant(tmp_path, raw_default)

    assert (config.experiment.npmi.top_n, config.expert_samples.terms) == (2, 10)


def test_the_expert_samples_block_is_outside_the_experiment_declaration(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    declared = load_config(DEFAULT_CONFIG_PATH).experiment_declaration_sha256()
    raw_default["expert_samples"]["seed"] = 1
    raw_default["expert_samples"]["terms"] = 5

    assert load_variant(tmp_path, raw_default).experiment_declaration_sha256() == declared


def test_the_openalex_block_declares_t25s_download_values() -> None:
    openalex = load_config(DEFAULT_CONFIG_PATH).openalex

    assert str(openalex.base_url) == "https://api.openalex.org/"
    assert openalex.model_dump(exclude={"base_url"}) == {
        "per_page": 200,
        "request_interval_seconds": 1.0,
        "timeout_seconds": 30.0,
        "max_retries": 3,
        "backoff_seconds": 2.0,
    }


@pytest.mark.parametrize(
    "key",
    [
        "base_url",
        "per_page",
        "request_interval_seconds",
        "timeout_seconds",
        "max_retries",
        "backoff_seconds",
    ],
)
def test_every_openalex_value_must_be_declared(
    raw_default: dict[str, Any], tmp_path: Path, key: str
) -> None:
    del raw_default["openalex"][key]

    with pytest.raises(ValidationError, match=f"openalex.{key}"):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    ("base_url", "message"),
    [
        ("https://api.openalex.org/?mailto=nombre.inventado@example.org", "no query"),
        ("https://api.openalex.org/?api_key=clave-inventada", "no query"),
        ("https://usuario:clave@api.openalex.org", "no user name or password"),
        ("https://api.openalex.org/#topics", "no fragment"),
        ("http://api.openalex.org", "https"),
    ],
    ids=["mailto", "api-key", "credentials", "fragment", "plain-http"],
)
def test_an_openalex_url_that_could_carry_personal_data_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path, base_url: str, message: str
) -> None:
    raw_default["openalex"]["base_url"] = base_url

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


def test_an_openalex_url_may_name_a_path(raw_default: dict[str, Any], tmp_path: Path) -> None:
    raw_default["openalex"]["base_url"] = "https://mirror.example.org/openalex/"

    openalex = load_variant(tmp_path, raw_default).openalex

    assert str(openalex.base_url) == "https://mirror.example.org/openalex/"


def test_the_openalex_block_is_outside_the_experiment_declaration(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    declared = load_config(DEFAULT_CONFIG_PATH).experiment_declaration_sha256()
    raw_default["openalex"]["per_page"] = 50
    raw_default["openalex"]["max_retries"] = 0

    assert load_variant(tmp_path, raw_default).experiment_declaration_sha256() == declared


def test_the_openalex_block_leaves_the_harvest_settings_alone(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    raw_default["openalex"].update(
        {"request_interval_seconds": 5.0, "max_retries": 0, "base_url": "https://example.org"}
    )

    repository = load_variant(tmp_path, raw_default).repository

    assert str(repository.base_url).rstrip("/") == "https://repositorio.ucsm.edu.pe"
    assert (repository.page_size, repository.max_retries) == (100, 3)
    assert repository.request_interval_seconds == 1.0


def test_the_openalex_assignment_block_declares_t25s_second_slice_values() -> None:
    assignment = load_config(DEFAULT_CONFIG_PATH).openalex_assignment

    assert assignment.model_dump() == {
        "top_k": 3,
        "review_sample_per_program": 6,
        "seed": 20261211,
    }


@pytest.mark.parametrize("key", ["top_k", "review_sample_per_program", "seed"])
def test_every_openalex_assignment_value_must_be_declared(
    raw_default: dict[str, Any], tmp_path: Path, key: str
) -> None:
    del raw_default["openalex_assignment"][key]

    with pytest.raises(ValidationError, match=f"openalex_assignment.{key}"):
        load_variant(tmp_path, raw_default)


def test_the_openalex_assignment_block_is_outside_the_experiment_declaration(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    declared = load_config(DEFAULT_CONFIG_PATH).experiment_declaration_sha256()
    raw_default["openalex_assignment"].update(
        {"top_k": 5, "review_sample_per_program": 10, "seed": 1}
    )

    assert load_variant(tmp_path, raw_default).experiment_declaration_sha256() == declared


def test_the_openalex_assignment_block_leaves_the_download_settings_alone(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    raw_default["openalex_assignment"].update({"top_k": 7, "seed": 5})

    config = load_variant(tmp_path, raw_default)

    assert config.openalex.per_page == 200
    assert config.openalex.max_retries == 3
    assert config.expert_samples.seed == 20261031


def test_a_rare_share_not_below_the_present_share_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    raw_default["gaps"]["rare_max_share"] = raw_default["gaps"]["present_min_share"]

    with pytest.raises(ValidationError, match="rare_max_share"):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize("k_step", [3, 9])
def test_kmeans_sweep_that_would_miss_k_stop_is_rejected(k_step: int) -> None:
    # The sweep spans 11 - 3 = 8, which neither step divides.
    with pytest.raises(ValidationError, match="k_step"):
        KMeansConfig(k_start=3, k_stop=11, k_step=k_step)


@pytest.mark.parametrize(
    ("k_start", "k_stop", "k_step", "expected"),
    [(2, 3, 1, (2, 3)), (3, 11, 4, (3, 7, 11)), (5, 20, 15, (5, 20))],
    ids=["smallest-k_start", "k_stop-reached-in-steps", "k_step-equal-to-span"],
)
def test_kmeans_sweep_includes_both_k_start_and_k_stop(
    k_start: int, k_stop: int, k_step: int, expected: tuple[int, ...]
) -> None:
    sweep = KMeansConfig(k_start=k_start, k_stop=k_stop, k_step=k_step)

    assert sweep.k_values() == expected


# Each sweep breaks exactly one rule, so a missing check cannot hide behind another one.
@pytest.mark.parametrize(
    ("k_start", "k_stop", "k_step", "field"),
    [(1, 3, 1, "k_start"), (3, 11, 0, "k_step"), (10, 10, 1, "k_start"), (11, 10, 1, "k_start")],
    ids=["k_start-below-2", "zero-k_step", "k_start-equal-to-k_stop", "k_start-above-k_stop"],
)
def test_kmeans_sweep_with_bounds_outside_the_contract_is_rejected(
    k_start: int, k_stop: int, k_step: int, field: str
) -> None:
    with pytest.raises(ValidationError, match=field):
        KMeansConfig(k_start=k_start, k_stop=k_stop, k_step=k_step)


@pytest.mark.parametrize(
    "dotted_key",
    [
        "unexpected_key",
        "umap.unexpected_key",
        "extraction.unexpected_key",
        "extraction.header_footer.unexpected_key",
        "objectives.unexpected_key",
        "objectives.verification_sample.unexpected_key",
        "tfidf.unexpected_key",
        "tfidf.expected.unexpected_key",
        "experiment.unexpected_key",
        "experiment.kmeans.unexpected_key",
        "experiment.npmi.sensitivity.unexpected_key",
        "experiment.selection.gates.unexpected_key",
        "experiment.acceptance.unexpected_key",
        "topic_map.unexpected_key",
        "topic_map.projection.unexpected_key",
        "labeling.unexpected_key",
        "redundancy.unexpected_key",
        "temporal.unexpected_key",
        "temporal.sample.unexpected_key",
        "proposal.unexpected_key",
        "expert_samples.unexpected_key",
        "openalex.unexpected_key",
        "openalex_assignment.unexpected_key",
    ],
)
def test_unknown_keys_are_rejected(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str
) -> None:
    set_value(raw_default, dotted_key, 1)

    with pytest.raises(ValidationError, match="unexpected_key"):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    ("written_line", "repeated_line", "key"),
    [
        ("seeds: [7, 13, 21, 42, 73]\n", "seeds: [1, 2, 3, 4, 5]\n", "seeds"),
        ("umap:\n  n_neighbors: 15\n", "  n_neighbors: 30\n", "n_neighbors"),
        ("    min_share: 0.3\n", "    min_share: 0.9\n", "min_share"),
    ],
    ids=["seeds", "umap.n_neighbors", "extraction.header_footer.min_share"],
)
def test_keys_written_twice_are_rejected(
    tmp_path: Path, written_line: str, repeated_line: str, key: str
) -> None:
    default_text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    assert default_text.count(written_line) == 1
    text = default_text.replace(written_line, written_line + repeated_line)

    with pytest.raises(yaml.YAMLError, match=f"duplicate key '{key}'"):
        load_text(tmp_path, text)


def test_a_written_key_overrides_a_merged_key(raw_default: dict[str, Any], tmp_path: Path) -> None:
    umap_literal = (
        "{<<: {n_neighbors: 10, n_components: 2, min_dist: 0.5, metric: euclidean},"
        " n_neighbors: 30}"
    )

    umap = load_with_literal(tmp_path, raw_default, "umap", umap_literal).umap

    assert umap.n_neighbors == 30
    assert (umap.n_components, umap.min_dist, umap.metric) == (2, 0.5, "euclidean")


@pytest.mark.parametrize(
    ("dotted_key", "literal", "key"),
    [
        (
            "umap",
            "{<<: {n_neighbors: 10, n_neighbors: 20, n_components: 2, min_dist: 0.5,"
            " metric: euclidean}}",
            "n_neighbors",
        ),
        (
            "umap",
            "{<<: [{n_neighbors: 10, n_neighbors: 20},"
            " {n_components: 2, min_dist: 0.5, metric: euclidean}]}",
            "n_neighbors",
        ),
        (
            "snapshot.programs",
            "[&base {key: sistemas, key: minas, name: Engineering}, {<<: *base, key: industrial}]",
            "key",
        ),
    ],
    ids=["inline-source", "source-in-a-list", "anchored-source"],
)
def test_keys_written_twice_inside_a_merge_source_are_rejected(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str, literal: str, key: str
) -> None:
    with pytest.raises(yaml.YAMLError, match=f"duplicate key '{key}'"):
        load_with_literal(tmp_path, raw_default, dotted_key, literal)


# Each program keeps its own collection uuid, so only the name comes from the anchor.
@pytest.mark.parametrize(
    "programs_literal",
    [
        "[&base {key: sistemas, name: Engineering,"
        " collection_uuid: '00000000-0000-4000-8000-000000000001'},"
        " {<<: *base, key: industrial, collection_uuid: '00000000-0000-4000-8000-000000000002'},"
        " {<<: *base, key: minas, collection_uuid: '00000000-0000-4000-8000-000000000003'}]",
        "[{<<: &base {name: Engineering}, key: sistemas,"
        " collection_uuid: '00000000-0000-4000-8000-000000000001'},"
        " {<<: *base, key: industrial, collection_uuid: '00000000-0000-4000-8000-000000000002'},"
        " {<<: *base, key: minas, collection_uuid: '00000000-0000-4000-8000-000000000003'}]",
    ],
    ids=["anchored-item", "anchored-merge-source"],
)
def test_an_anchor_reused_by_several_mappings_loads(
    raw_default: dict[str, Any], tmp_path: Path, programs_literal: str
) -> None:
    config = load_with_literal(tmp_path, raw_default, "snapshot.programs", programs_literal)

    assert [(program.key, program.name) for program in config.snapshot.programs] == [
        ("sistemas", "Engineering"),
        ("industrial", "Engineering"),
        ("minas", "Engineering"),
    ]


def test_paths_resolve_against_the_given_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(DEFAULT_CONFIG_PATH)

    resolved = config.paths.resolve_against(Path("project"))

    project_root = tmp_path.resolve() / "project"
    assert resolved.data_dir == project_root / "data"
    assert resolved.results_dir == project_root / "results"
    assert resolved.tessdata_dir == project_root / "tessdata"
    assert resolved.data_dir.is_absolute()


@pytest.mark.parametrize("nested_path", ["data/sub", "data/v1..v2"])
def test_nested_paths_resolve_inside_the_project_root(
    raw_default: dict[str, Any], tmp_path: Path, nested_path: str
) -> None:
    raw_default["paths"]["data_dir"] = nested_path
    # The verification workbook and the drawn pairs must stay inside data_dir, so they move along.
    raw_default["objectives"]["verification_sample"]["workbook_dir"] = f"{nested_path}/labels"
    raw_default["labeling"]["records_dir"] = f"{nested_path}/labels/labeled_set"

    resolved = load_variant(tmp_path, raw_default).paths.resolve_against(tmp_path)

    assert resolved.data_dir == tmp_path.resolve() / nested_path


def test_resolution_refuses_a_location_outside_the_project_root(tmp_path: Path) -> None:
    # model_construct skips validation. It stands in for a location that only leaves
    # the root once resolved, such as a symbolic link that points elsewhere.
    unchecked = PathsConfig.model_construct(
        data_dir=Path("../outside"), results_dir=Path("results"), tessdata_dir=Path("tessdata")
    )

    with pytest.raises(ValueError, match="data_dir"):
        unchecked.resolve_against(tmp_path / "project")


def test_resolution_refuses_a_symbolic_link_that_leaves_the_project_root(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    outside = tmp_path / "outside"
    project_root.mkdir()
    outside.mkdir()
    try:
        (project_root / "data").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(
            "cannot create a directory symlink here; on Windows this needs Developer Mode "
            f"or an elevated shell ({error})"
        )
    paths = PathsConfig(
        data_dir=Path("data"), results_dir=Path("results"), tessdata_dir=Path("tessdata")
    )

    with pytest.raises(ValueError, match="data_dir resolves to .*, outside the project root"):
        paths.resolve_against(project_root)


def test_loaded_config_is_immutable() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)

    with pytest.raises(ValidationError):
        config.chunking.max_tokens = 64


def test_snapshot_years_must_be_ordered(raw_default: dict[str, Any]) -> None:
    snapshot = raw_default["snapshot"] | {"year_start": 2027}

    with pytest.raises(ValidationError, match="year_start"):
        SnapshotConfig.model_validate(snapshot)


def test_a_program_without_a_collection_uuid_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    del raw_default["snapshot"]["programs"][1]["collection_uuid"]

    with pytest.raises(ValidationError, match="collection_uuid"):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    ("collection_uuid", "message"),
    [("not-a-uuid", "collection_uuid"), (SISTEMAS_COLLECTION, "collection uuids must be unique")],
    ids=["malformed", "shared-with-another-program"],
)
def test_a_program_collection_that_is_malformed_or_shared_is_rejected(
    raw_default: dict[str, Any], tmp_path: Path, collection_uuid: str, message: str
) -> None:
    raw_default["snapshot"]["programs"][1]["collection_uuid"] = collection_uuid

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


def test_harvest_settings_take_their_defaults_when_omitted(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    for key in ("page_size", "request_interval_seconds", "max_retries"):
        del raw_default["repository"][key]

    repository = load_variant(tmp_path, raw_default).repository

    assert (repository.page_size, repository.max_retries) == (100, 3)
    assert repository.request_interval_seconds == 1.0


@pytest.mark.parametrize(
    ("dotted_key", "value"),
    [
        (
            "snapshot.programs",
            [
                {
                    "key": "minas",
                    "name": "A",
                    "collection_uuid": "00000000-0000-4000-8000-00000000000a",
                },
                {
                    "key": "minas",
                    "name": "B",
                    "collection_uuid": "00000000-0000-4000-8000-00000000000b",
                },
            ],
        ),
        ("repository.page_size", 0),
        ("repository.page_size", 1001),
        ("repository.request_interval_seconds", 0.5),
        ("repository.request_interval_seconds", 60.5),
        ("repository.max_retries", -1),
        ("repository.max_retries", 11),
        ("ocr.dpi", 71),
        ("ocr.dpi", 601),
        ("extraction.min_text_chars", 0),
        ("extraction.ocr_window_pages", -1),
        ("extraction.header_footer.edge_lines", 0),
        ("extraction.header_footer.edge_lines", 11),
        ("extraction.header_footer.min_share", 0.0),
        ("extraction.header_footer.min_share", 1.1),
        ("extraction.header_footer.min_pages", 1),
        ("chunking.max_tokens", 15),
        ("embedding.models", []),
        ("embedding.models", ["org/model", "org/model"]),
        ("embedding.batch_size", 0),
        ("embedding.device", "gpu"),
        ("embedding.threads", 0),
        ("embedding.document_vector", "max_mean"),
        ("embedding.sensitivity_cosine_threshold", 1.1),
        ("embedding.expected.documents", -1),
        ("tfidf.max_ngram", 0),
        ("tfidf.max_ngram", 3),
        ("tfidf.min_df", 0),
        ("tfidf.max_df", 0.0),
        ("tfidf.max_df", 1.1),
        ("tfidf.document_vector", "plain_mean"),
        ("tfidf.sensitivity_cosine_threshold", -0.1),
        ("tfidf.sensitivity_cosine_threshold", 1.1),
        ("tfidf.expected.documents", -1),
        ("tfidf.expected.terms", 0),
        ("hdbscan.min_cluster_sizes", [1, 5]),
        ("hdbscan.min_cluster_sizes", [5, 5]),
        ("hdbscan.min_cluster_sizes", [10, 5]),
        ("experiment.clustering_space", "pca"),
        ("experiment.kmeans.n_init", 0),
        ("experiment.kmeans.n_init", "auto"),
        ("experiment.kmeans.init", "k-means"),
        ("experiment.hdbscan.min_samples", 0),
        ("experiment.hdbscan.metric", "cosine"),
        ("experiment.hdbscan.cluster_selection_method", "max"),
        ("experiment.baseline.representation", "minilm"),
        ("experiment.baseline.algorithm", "hdbscan"),
        ("experiment.baseline.space", "umap"),
        ("experiment.k_choice", "one_standard_error"),
        ("experiment.mcs_choice", "max_seed_mean_silhouette"),
        ("experiment.ctfidf.vocabulary", "class_terms"),
        ("experiment.ctfidf.counts", "joined_documents"),
        ("experiment.ctfidf.weighting", "bm25"),
        ("experiment.ctfidf.tie_order", "unstable"),
        ("experiment.npmi.top_n", 1),
        ("experiment.npmi.unit", "sentence"),
        ("experiment.npmi.reference", "wikipedia"),
        ("experiment.npmi.absent_terms", "skip"),
        ("experiment.npmi.sensitivity.unit", "paragraph"),
        ("experiment.ari.noise_handling", "drop_noise"),
        ("experiment.ari.sensitivity", "exclude_both"),
        ("topic_map.projection.method", "tsne"),
        ("topic_map.projection.n_neighbors", 1),
        ("topic_map.projection.min_dist", -0.1),
        ("topic_map.projection.min_dist", 1.1),
        ("topic_map.projection.metric", ""),
        ("experiment.selection.gates.min_mean_ari", 0.0),
        ("experiment.selection.gates.min_mean_ari", 1.1),
        ("experiment.selection.gates.max_mean_noise_fraction", -0.1),
        ("experiment.selection.gates.max_mean_noise_fraction", 1.0),
        ("experiment.selection.seeded_tie_tolerance", "none"),
        ("experiment.selection.f1.bootstrap_resamples", 0),
        ("experiment.selection.f1.bootstrap_seed", -1),
        ("experiment.selection.f1.bootstrap_seed", 2**32),
        ("experiment.selection.f1.interval", 0.0),
        ("experiment.selection.f1.interval", 1.0),
        ("experiment.selection.fallbacks.algorithm", "dbscan"),
        ("experiment.selection.fallbacks.model", ""),
        ("experiment.selection.representative_run", "first_seed"),
        ("experiment.acceptance.stability_max_cv", 0.0),
        ("experiment.acceptance.stability_max_cv", 1.1),
        ("seeds", [7, 13, 21, 42]),
        ("seeds", [7, 13, 21, 42, 73, 99]),
        ("redundancy.cv_folds", 1),
        ("redundancy.cv_seed", -1),
        ("redundancy.cv_seed", 2**32),
        ("redundancy.f1_tie", "middle_tau"),
        ("redundancy.f1_tie", None),
        ("redundancy.final_tau", "median_tau"),
        ("redundancy.final_tau", None),
        ("redundancy.cv_stratified", None),
        ("redundancy.known_duplicates", [["DOC-1b29cde4", "DOC-1b29cde4"]]),
        ("redundancy.known_duplicates", [["DOC-1b29cde4"]]),
        ("redundancy.known_duplicates", [["DOC-1b29cde4", "DOC-b2303c69", "DOC-00000000"]]),
        ("redundancy.known_duplicates", [["doc-1b29cde4", "DOC-b2303c69"]]),
        ("redundancy.known_duplicates", [["DOC-1b29cde", "DOC-b2303c69"]]),
        (
            "redundancy.known_duplicates",
            [["DOC-1b29cde4", "DOC-b2303c69"], ["DOC-b2303c69", "DOC-1b29cde4"]],
        ),
        ("recommender.top_k", 0),
        ("recommender.mmr_lambda", -0.1),
        ("recommender.mmr_lambda", 1.1),
        ("gaps.temporal_split_year", 2021),
        ("gaps.temporal_split_year", 2027),
        ("gaps.npmi_floor_quantile", -0.1),
        ("gaps.npmi_floor_quantile", 1.1),
        ("gaps.min_affinity", 0),
        ("gaps.present_min_count", 0),
        ("gaps.present_min_share", 0.0),
        ("gaps.present_min_share", 1.1),
        ("gaps.rare_max_share", -0.01),
        ("gaps.rare_max_share", 0.05),
        ("gaps.min_decline", 0.0),
        ("gaps.min_decline", 1.1),
        ("gaps.stability_min_overlap", 0.0),
        ("gaps.stability_min_overlap", 1.1),
        ("objectives.general_max_chars", 0),
        ("objectives.specific_max_chars", 0),
        ("objectives.min_chars", 0),
        ("objectives.verification_sample.per_program", 0),
        ("objectives.verification_sample.seed", -1),
        ("objectives.verification_sample.seed", 2**32),
        ("labeling.seed", -1),
        ("labeling.seed", 2**32),
        ("labeling.sbert_high_per_model", 0),
        ("labeling.tfidf_high", 0),
        ("labeling.mid_range", 0),
        ("labeling.random", 0),
        ("labeling.top_share", 0.0),
        ("labeling.top_share", 1.0),
        ("labeling.mid_low", 0.0),
        ("labeling.mid_high", 1.1),
        ("labeling.stratum_floor", -1),
        ("labeling.pilot_size", 0),
        ("labeling.pilot_floor", 0),
        ("labeling.top_share", "0.01"),
        ("labeling.random", 30.0),
        ("temporal.split_year", "2025"),
        ("temporal.split_year", 2025.0),
        ("temporal.sample.seed", -1),
        ("temporal.sample.seed", 2**32),
        ("temporal.sample.size", 0),
        ("temporal.sample.atypical", -1),
        ("temporal.sample.program_floor", -1),
        ("temporal.sample.size", 40.0),
        ("proposal.atypical_scope", "local"),
        ("proposal.atypical_method", "mean"),
        ("proposal.atypical_method", None),
        ("expert_samples.seed", -1),
        ("expert_samples.seed", 2**32),
        ("expert_samples.seed", "20261031"),
        ("expert_samples.assignments_per_program", 0),
        ("expert_samples.group_examples", 0),
        ("expert_samples.queries_per_program", 0),
        ("expert_samples.ranking_size", 0),
        ("expert_samples.topics", 0),
        ("expert_samples.topic_examples", 0),
        ("expert_samples.gaps_per_rule", 0),
        ("expert_samples.gap_examples", 0),
        ("expert_samples.terms", 0),
        ("expert_samples.ranking_size", 5.0),
        ("expert_samples.saturation_method", "mean"),
        ("expert_samples.saturation_boundary", "middle"),
        ("expert_samples.saturation_boundary", None),
        ("openalex.per_page", 0),
        ("openalex.per_page", 201),
        ("openalex.request_interval_seconds", 0.5),
        ("openalex.request_interval_seconds", 60.5),
        ("openalex.timeout_seconds", 0.5),
        ("openalex.timeout_seconds", 300.5),
        ("openalex.max_retries", -1),
        ("openalex.max_retries", 11),
        ("openalex.backoff_seconds", 0.5),
        ("openalex.backoff_seconds", 60.5),
        ("openalex.base_url", "not a url"),
        ("openalex_assignment.top_k", 0),
        ("openalex_assignment.top_k", 21),
        ("openalex_assignment.review_sample_per_program", 0),
        ("openalex_assignment.review_sample_per_program", 51),
        ("openalex_assignment.seed", -1),
        ("openalex_assignment.seed", 2**32),
    ],
)
def test_values_outside_the_contract_are_rejected(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str, value: Any
) -> None:
    set_value(raw_default, dotted_key, value)

    with pytest.raises(ValidationError):
        load_variant(tmp_path, raw_default)


# Lax validation would turn "15" into 15 and true into 1, so these values would either load
# or fail a range check. The error type shows that the input type itself is refused.
@pytest.mark.parametrize(
    ("dotted_key", "value", "error_type"),
    [
        ("umap.n_neighbors", "15", "int_type"),
        ("repository.page_size", "100", "int_type"),
        ("repository.max_retries", 3.0, "int_type"),
        ("repository.request_interval_seconds", "1.0", "float_type"),
        ("ocr.dpi", True, "int_type"),
        ("recommender.top_k", True, "int_type"),
        ("kmeans.k_step", 2.0, "int_type"),
        ("seeds", ["7", 13, 21, 42, 73], "int_type"),
        ("recommender.mmr_lambda", "0.7", "float_type"),
        ("extraction.min_text_chars", "50", "int_type"),
        ("extraction.ocr_window_pages", 100.0, "int_type"),
        ("extraction.header_footer.edge_lines", True, "int_type"),
        ("extraction.header_footer.min_share", "0.3", "float_type"),
        ("objectives.general_max_chars", "1200", "int_type"),
        ("objectives.min_chars", 40.0, "int_type"),
        ("objectives.verification_sample.per_program", 12.0, "int_type"),
        ("objectives.verification_sample.seed", True, "int_type"),
        ("tfidf.max_ngram", True, "int_type"),
        ("tfidf.min_df", 2.0, "int_type"),
        ("tfidf.max_df", "1.0", "float_type"),
        ("tfidf.sublinear_tf", "true", "bool_type"),
        ("tfidf.sublinear_tf", 1, "bool_type"),
        ("experiment.kmeans.n_init", "10", "int_type"),
        ("experiment.kmeans.n_init", 10.0, "int_type"),
        ("experiment.hdbscan.min_samples", "5", "int_type"),
        ("experiment.baseline.matched_k", "true", "bool_type"),
        ("experiment.ctfidf.include_noise_class", 1, "bool_type"),
        ("experiment.npmi.top_n", True, "int_type"),
        ("experiment.npmi.sensitivity.window_size", 10.0, "int_type"),
        ("experiment.selection.gates.min_mean_ari", "0.65", "float_type"),
        ("experiment.selection.gates.max_mean_noise_fraction", "0.30", "float_type"),
        ("experiment.selection.f1.bootstrap_resamples", 2000.0, "int_type"),
        ("experiment.selection.f1.bootstrap_seed", True, "int_type"),
        ("experiment.selection.f1.interval", "0.95", "float_type"),
        ("experiment.acceptance.stability_max_cv", "0.10", "float_type"),
        ("redundancy.cv_seed", True, "int_type"),
        ("redundancy.cv_seed", 7.0, "int_type"),
        ("redundancy.cv_seed", "7", "int_type"),
        ("redundancy.cv_stratified", "true", "bool_type"),
        ("redundancy.cv_stratified", 1, "bool_type"),
        ("topic_map.projection.n_neighbors", 15.0, "int_type"),
        ("topic_map.projection.min_dist", "0.0", "float_type"),
        ("openalex.per_page", "200", "int_type"),
        ("openalex.per_page", 200.0, "int_type"),
        ("openalex.max_retries", True, "int_type"),
        ("openalex.timeout_seconds", "30", "float_type"),
        ("openalex_assignment.top_k", "3", "int_type"),
        ("openalex_assignment.top_k", 3.0, "int_type"),
        ("openalex_assignment.review_sample_per_program", True, "int_type"),
        ("openalex_assignment.seed", "20261211", "int_type"),
    ],
)
def test_numeric_fields_refuse_values_of_another_type(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str, value: Any, error_type: str
) -> None:
    set_value(raw_default, dotted_key, value)

    with pytest.raises(ValidationError) as caught:
        load_variant(tmp_path, raw_default)

    assert error_type in {error["type"] for error in caught.value.errors()}


# Under YAML 1.1 a float needs a dot, and an exponent needs a sign, so PyYAML reads 1e-3
# as a string. The loader reads every YAML 1.2 exponent form as a float.
@pytest.mark.parametrize(
    ("notation", "expected"),
    [
        ("1e-3", 0.001),
        ("7e-1", 0.7),
        ("7E-1", 0.7),
        ("+70e-2", 0.7),
        (".7e0", 0.7),
        ("0.07e1", 0.7),
        ("1E0", 1.0),
        ("7.0e-1", 0.7),
    ],
)
def test_float_fields_accept_scientific_notation(
    raw_default: dict[str, Any], tmp_path: Path, notation: str, expected: float
) -> None:
    config = load_with_literal(tmp_path, raw_default, "recommender.mmr_lambda", notation)

    assert config.recommender.mmr_lambda == pytest.approx(expected)


def test_scientific_notation_above_a_float_bound_fails_the_range_check(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(ValidationError) as caught:
        load_with_literal(tmp_path, raw_default, "recommender.mmr_lambda", "1E3")

    assert {error["type"] for error in caught.value.errors()} == {"less_than_equal"}


@pytest.mark.parametrize("notation", ["300.0", "3e2", "3.0e+2"])
def test_integer_fields_refuse_floats_in_any_notation(
    raw_default: dict[str, Any], tmp_path: Path, notation: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        load_with_literal(tmp_path, raw_default, "ocr.dpi", notation)

    assert {error["type"] for error in caught.value.errors()} == {"int_type"}


def test_the_global_safe_loader_still_reads_plain_exponents_as_text() -> None:
    assert yaml.safe_load("1e-3") == "1e-3"


@pytest.mark.parametrize(
    ("dotted_key", "value"),
    [
        ("repository.page_size", 1),
        ("repository.page_size", 1000),
        ("repository.request_interval_seconds", 1),
        ("repository.request_interval_seconds", 60.0),
        ("repository.max_retries", 0),
        ("repository.max_retries", 10),
        ("openalex.per_page", 1),
        ("openalex.per_page", 200),
        ("openalex.request_interval_seconds", 1),
        ("openalex.request_interval_seconds", 60.0),
        ("openalex.timeout_seconds", 1.0),
        ("openalex.timeout_seconds", 300.0),
        ("openalex.max_retries", 0),
        ("openalex.max_retries", 10),
        ("openalex.backoff_seconds", 1.0),
        ("openalex.backoff_seconds", 60.0),
        ("openalex_assignment.top_k", 1),
        ("openalex_assignment.top_k", 20),
        ("openalex_assignment.review_sample_per_program", 1),
        ("openalex_assignment.review_sample_per_program", 50),
        ("openalex_assignment.seed", 0),
        ("openalex_assignment.seed", 2**32 - 1),
        ("ocr.dpi", 72),
        ("ocr.dpi", 600),
        ("extraction.min_text_chars", 1),
        ("extraction.ocr_window_pages", 0),
        ("extraction.header_footer.edge_lines", 1),
        ("extraction.header_footer.edge_lines", 10),
        ("extraction.header_footer.min_share", 1.0),
        ("extraction.header_footer.min_share", 1),
        ("extraction.header_footer.min_pages", 2),
        ("chunking.max_tokens", 16),
        ("embedding.batch_size", 1),
        ("embedding.device", "cuda:0"),
        ("embedding.threads", 1),
        ("embedding.document_vector", "plain_mean"),
        ("embedding.sensitivity_cosine_threshold", 0),
        ("tfidf.max_ngram", 1),
        ("tfidf.min_df", 1),
        ("tfidf.max_df", 1),
        ("tfidf.max_df", 0.001),
        ("tfidf.sublinear_tf", False),
        ("tfidf.document_vector", "concatenated"),
        ("tfidf.sensitivity_cosine_threshold", 0),
        ("tfidf.sensitivity_cosine_threshold", 1.0),
        ("umap.min_dist", 0),
        ("hdbscan.min_cluster_sizes", [2]),
        ("experiment.kmeans.n_init", 1),
        ("experiment.kmeans.init", "random"),
        ("experiment.hdbscan.min_samples", 1),
        ("experiment.hdbscan.cluster_selection_method", "leaf"),
        ("experiment.baseline.matched_k", False),
        ("experiment.ctfidf.include_noise_class", False),
        ("experiment.npmi.top_n", 2),
        ("experiment.npmi.sensitivity.window_size", 2),
        ("experiment.selection.gates.min_mean_ari", 1.0),
        ("experiment.selection.gates.min_mean_ari", 1),
        ("experiment.selection.gates.max_mean_noise_fraction", 0.0),
        ("experiment.selection.gates.max_mean_noise_fraction", 0),
        ("experiment.selection.f1.bootstrap_resamples", 1),
        ("experiment.selection.f1.bootstrap_seed", 0),
        ("experiment.selection.f1.bootstrap_seed", 2**32 - 1),
        ("experiment.selection.f1.interval", 0.5),
        ("experiment.selection.fallbacks.algorithm", "hdbscan"),
        ("experiment.selection.fallbacks.model", MPNET),
        ("experiment.acceptance.stability_max_cv", 1.0),
        ("redundancy.cv_folds", 2),
        ("redundancy.cv_seed", 0),
        ("redundancy.cv_seed", 2**32 - 1),
        ("redundancy.cv_stratified", False),
        ("redundancy.f1_tie", "lowest_tau"),
        ("redundancy.final_tau", "fold_mean"),
        ("redundancy.known_duplicates", []),
        ("recommender.top_k", 1),
        ("recommender.mmr_lambda", 0.0),
        ("recommender.mmr_lambda", 1.0),
        ("recommender.mmr_lambda", 1),
        ("gaps.temporal_split_year", 2026),
        ("gaps.stability_min_runs", 5),
        ("gaps.npmi_floor_quantile", 0.0),
        ("gaps.npmi_floor_quantile", 1.0),
        ("gaps.min_affinity", 2),
        ("gaps.present_min_share", 1.0),
        ("gaps.rare_max_share", 0.049),
        ("gaps.min_decline", 1.0),
        ("gaps.stability_min_overlap", 1.0),
        ("objectives.min_chars", 1),
        ("objectives.min_chars", 1199),
        ("objectives.specific_max_chars", 1),
        ("objectives.verification_sample.per_program", 1),
        ("objectives.verification_sample.seed", 0),
        ("objectives.verification_sample.seed", 2**32 - 1),
        ("objectives.verification_sample.workbook_dir", "data"),
        ("topic_map.projection.method", "pca"),
        ("topic_map.projection.n_neighbors", 2),
        ("topic_map.projection.min_dist", 1.0),
        ("labeling.stratum_floor", 0),
        ("labeling.stratum_floor", 3),
        ("labeling.tfidf_high", 12),
        ("labeling.mid_high", 1.0),
        ("labeling.mid_low", 0.989),
        ("labeling.pilot_size", 8),
        ("labeling.records_dir", "data"),
    ],
)
def test_boundary_values_are_accepted(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str, value: Any
) -> None:
    set_value(raw_default, dotted_key, value)

    assert isinstance(load_variant(tmp_path, raw_default), AppConfig)


def test_the_known_duplicates_are_outside_the_experiment_declaration(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    declared = load_config(DEFAULT_CONFIG_PATH).experiment_declaration_sha256()
    set_value(raw_default, "redundancy.known_duplicates", [])

    assert load_variant(tmp_path, raw_default).experiment_declaration_sha256() == declared


def test_the_projection_of_the_map_is_outside_the_experiment_declaration(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    declared = load_config(DEFAULT_CONFIG_PATH).experiment_declaration_sha256()
    set_value(raw_default, "topic_map.projection.method", "pca")
    set_value(raw_default, "topic_map.projection.n_neighbors", 30)

    assert load_variant(tmp_path, raw_default).experiment_declaration_sha256() == declared


@pytest.mark.parametrize("min_chars", [1200, 1500])
def test_objectives_min_chars_must_stay_below_the_general_cap(
    raw_default: dict[str, Any], tmp_path: Path, min_chars: int
) -> None:
    raw_default["objectives"]["min_chars"] = min_chars

    with pytest.raises(ValidationError, match="min_chars"):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    ("workbook_dir", "message"),
    [
        ("/srv/labels", "must be relative to the project root"),
        ("C:/labels", "must be relative to the project root"),
        ("data/../results/labels", "must not contain '..' segments"),
        ("results/objectives_check", "must lie inside paths.data_dir"),
        ("labels", "must lie inside paths.data_dir"),
    ],
    ids=["posix-absolute", "windows-absolute", "parent-segment", "tracked-results", "root"],
)
def test_the_verification_workbook_must_stay_in_the_ignored_data_directory(
    raw_default: dict[str, Any], tmp_path: Path, workbook_dir: str, message: str
) -> None:
    # The workbook holds thesis text, so it may only live under the gitignored data_dir.
    raw_default["objectives"]["verification_sample"]["workbook_dir"] = workbook_dir

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


def test_the_verification_workbook_follows_a_custom_data_directory(
    raw_default: dict[str, Any], tmp_path: Path
) -> None:
    raw_default["paths"]["data_dir"] = "corpus_data"
    raw_default["objectives"]["verification_sample"]["workbook_dir"] = "corpus_data/check"
    raw_default["labeling"]["records_dir"] = "corpus_data/pairs"

    config = load_variant(tmp_path, raw_default)

    assert config.objectives.verification_sample.workbook_dir == Path("corpus_data/check")


def make_directory_link(link: Path, target: Path) -> None:
    """Make ``link`` a link to the directory ``target``, or skip the test when none can be made.

    A symbolic link is tried first. On Windows it needs Developer Mode or an elevated shell,
    so a junction, which needs neither, is tried next.
    """
    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except (OSError, NotImplementedError) as symlink_error:
        error: Exception = symlink_error
    if sys.platform == "win32":
        import _winapi

        try:
            _winapi.CreateJunction(str(target), str(link))
            return
        except OSError as junction_error:
            error = junction_error
    pytest.skip(f"cannot create a directory link here ({error})")


def test_the_verification_workbook_directory_resolves_inside_the_project_root(
    tmp_path: Path,
) -> None:
    sample = load_config(DEFAULT_CONFIG_PATH).objectives.verification_sample

    resolved = sample.resolve_workbook_dir(tmp_path, Path("data"))

    assert resolved == tmp_path.resolve() / "data" / "labels" / "objectives_check"


def test_the_verification_workbook_resolution_refuses_a_location_outside_the_root(
    tmp_path: Path,
) -> None:
    sample = load_config(DEFAULT_CONFIG_PATH).objectives.verification_sample
    # model_copy skips validation, like a symbolic link that only leaves the root once resolved.
    unchecked = sample.model_copy(update={"workbook_dir": Path("../outside")})

    with pytest.raises(ValueError, match="workbook_dir resolves to .*, outside the project root"):
        unchecked.resolve_workbook_dir(tmp_path / "project", Path("data"))


def test_the_verification_workbook_resolution_refuses_a_link_that_leaves_the_data_directory(
    tmp_path: Path,
) -> None:
    # A link under data_dir to a folder that git tracks would put thesis text into git, while
    # the workbook directory still resolves inside the project root.
    project_root = tmp_path / "project"
    tracked = project_root / "results" / "labels"
    (project_root / "data").mkdir(parents=True)
    tracked.mkdir(parents=True)
    make_directory_link(project_root / "data" / "labels", tracked)
    sample = load_config(DEFAULT_CONFIG_PATH).objectives.verification_sample

    with pytest.raises(ValueError, match="workbook_dir resolves to .*, outside paths.data_dir"):
        sample.resolve_workbook_dir(project_root, Path("data"))


def test_a_workbook_that_resolves_outside_the_data_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Path.resolve is replaced so that data/labels leads to results/labels, as a link would,
    # which exercises the check on every platform, even one that cannot create links.
    project_root = tmp_path.resolve() / "project"
    linked = project_root / "data" / "labels"
    resolve = Path.resolve

    def resolve_through_a_link(path: Path, strict: bool = False) -> Path:
        resolved = resolve(path, strict)
        if resolved.is_relative_to(linked):
            return project_root / "results" / "labels" / resolved.relative_to(linked)
        return resolved

    monkeypatch.setattr(Path, "resolve", resolve_through_a_link)
    sample = load_config(DEFAULT_CONFIG_PATH).objectives.verification_sample

    with pytest.raises(ValueError, match="workbook_dir resolves to .*, outside paths.data_dir"):
        sample.resolve_workbook_dir(project_root, Path("data"))


def test_the_verification_workbook_follows_a_data_directory_that_is_a_link(
    tmp_path: Path,
) -> None:
    # Both locations are compared once resolved, so a data_dir that is itself a link to a
    # folder inside the project root still holds the workbook.
    project_root = tmp_path / "project"
    store = project_root / "store"
    store.mkdir(parents=True)
    make_directory_link(project_root / "data", store)
    sample = load_config(DEFAULT_CONFIG_PATH).objectives.verification_sample

    resolved = sample.resolve_workbook_dir(project_root, Path("data"))

    assert resolved == store.resolve() / "labels" / "objectives_check"


@pytest.mark.parametrize(
    ("dotted_key", "value", "message"),
    [
        ("fichas.expected.records", 765, "records .* must equal included"),
        ("fichas.expected.duplicates", 3, "records .* must equal included"),
        ("fichas.expected.metadata_only", 15, "included .* must equal objectives_extracted"),
        ("fichas.expected.included", -1, "greater than or equal to 0"),
        ("fichas.expected.included", "744", "valid integer"),
        ("fichas.expected.snapshot_id", "../20261002T224412Z", "snapshot_id"),
    ],
    ids=["records", "duplicates", "metadata-only", "negative", "quoted", "path-like-id"],
)
def test_the_expected_fichas_counts_must_be_whole_and_add_up(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str, value: Any, message: str
) -> None:
    # The build compares its counts with these, so a declaration that cannot hold is refused.
    set_value(raw_default, dotted_key, value)

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    ("dotted_key", "value", "message"),
    [
        ("chunking.expected.chunks", 5216, "chunks .* must equal title_chunks"),
        ("chunking.expected.body_chunks", 4474, "chunks .* must equal title_chunks"),
        ("chunking.expected.documents", 745, "title_chunks .* at least documents"),
        ("chunking.expected.chunks", "5217", "valid integer"),
        ("chunking.expected.snapshot_id", "../20261002T224412Z", "snapshot_id"),
    ],
    ids=["chunks", "body", "untitled-documents", "quoted", "path-like-id"],
)
def test_the_expected_chunk_counts_must_add_up(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str, value: Any, message: str
) -> None:
    # The chunk build compares its counts with these, so a declaration that cannot hold is
    # refused; every included thesis has a title, its own section of at least one chunk.
    set_value(raw_default, dotted_key, value)

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    ("dotted_key", "value", "message"),
    [
        ("embedding.expected.documents", 5218, "chunks .* at least documents"),
        ("embedding.expected.chunks", "5217", "valid integer"),
        ("embedding.expected.snapshot_id", "../20261002T224412Z", "snapshot_id"),
    ],
    ids=["documents-without-chunks", "quoted", "path-like-id"],
)
def test_the_expected_embedding_counts_must_hold(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str, value: Any, message: str
) -> None:
    # Every document has at least its title chunk, so it cannot outnumber the chunks.
    set_value(raw_default, dotted_key, value)

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    ("dotted_key", "value", "message"),
    [
        ("tfidf.expected.documents", 2217, "sections .* at least documents"),
        ("tfidf.expected.nonzeros", 743, "nonzeros .* at least documents"),
        ("tfidf.expected.terms", "14308", "valid integer"),
        ("tfidf.expected.snapshot_id", "../20261002T224412Z", "snapshot_id"),
    ],
    ids=["documents-without-sections", "zero-rows", "quoted", "path-like-id"],
)
def test_the_expected_tfidf_counts_must_hold(
    raw_default: dict[str, Any], tmp_path: Path, dotted_key: str, value: Any, message: str
) -> None:
    # Every document has its title section, and a document without a nonzero has no cosine.
    set_value(raw_default, dotted_key, value)

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


def test_a_wrong_pdf_must_name_another_item(raw_default: dict[str, Any], tmp_path: Path) -> None:
    raw_default["fichas"]["wrong_pdfs"][0]["pdf_of_handle"] = "20.500.12920/11777"

    with pytest.raises(ValidationError, match="must name another item"):
        load_variant(tmp_path, raw_default)


def test_a_wrong_pdf_may_be_declared_only_once(raw_default: dict[str, Any], tmp_path: Path) -> None:
    wrong_pdfs = raw_default["fichas"]["wrong_pdfs"]
    wrong_pdfs.append({**wrong_pdfs[0], "pdf_of_handle": "20.500.12920/1"})

    with pytest.raises(ValidationError, match="wrong-PDF item handles must be unique"):
        load_variant(tmp_path, raw_default)


def test_no_wrong_pdf_at_all_is_accepted(raw_default: dict[str, Any], tmp_path: Path) -> None:
    raw_default["fichas"]["wrong_pdfs"] = []

    assert load_variant(tmp_path, raw_default).fichas.wrong_pdfs == ()


# Each case breaks one rule that ties two values of the declaration together (D30).
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"experiment.npmi.window_size": 10}, "window_size must be null for document units"),
        (
            {"experiment.npmi.sensitivity.window_size": None},
            "window_size is required for window units",
        ),
        (
            {
                "experiment.npmi.sensitivity.unit": "document",
                "experiment.npmi.sensitivity.window_size": None,
            },
            "npmi.sensitivity must differ",
        ),
        (
            {
                "experiment.npmi.unit": "window",
                "experiment.npmi.window_size": 10,
            },
            "npmi.sensitivity must differ",
        ),
        ({"experiment.ari.sensitivity": "own_label"}, "ari.sensitivity must differ"),
        ({"hdbscan.min_cluster_sizes": [5, 15, 10, 20]}, "ascending"),
    ],
    ids=[
        "document-unit-with-a-window",
        "window-unit-without-a-window",
        "sensitivity-equal-to-the-documents",
        "sensitivity-equal-to-the-windows",
        "ari-sensitivity-equal",
        "sizes-out-of-order",
    ],
)
def test_the_experiment_declaration_must_hold_together(
    raw_default: dict[str, Any], tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    for dotted_key, value in changes.items():
        set_value(raw_default, dotted_key, value)

    with pytest.raises(ValidationError, match=message):
        load_variant(tmp_path, raw_default)


@pytest.mark.parametrize(
    "changes",
    [
        {
            "experiment.npmi.unit": "window",
            "experiment.npmi.window_size": 10,
            "experiment.npmi.sensitivity.unit": "document",
            "experiment.npmi.sensitivity.window_size": None,
        },
        {"experiment.npmi.unit": "window", "experiment.npmi.window_size": 50},
        {
            "experiment.ari.noise_handling": "exclude_either",
            "experiment.ari.sensitivity": "own_label",
        },
    ],
    ids=["windows-first", "two-window-sizes", "ari-swapped"],
)
def test_other_coherent_declarations_load(
    raw_default: dict[str, Any], tmp_path: Path, changes: dict[str, Any]
) -> None:
    for dotted_key, value in changes.items():
        set_value(raw_default, dotted_key, value)

    assert isinstance(load_variant(tmp_path, raw_default), AppConfig)
