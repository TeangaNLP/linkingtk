from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from linkingtk.datasets.polish_wsd import PolishWsdDataset

_SENSES = [
    {
        "sense": "zamek.1.n",
        "lemma": "zamek",
        "pos": "n",
        "variant": 1,
        "plwn_id": 11020,
        "definition": "warowna budowla mieszkalna.",
        "definition_source": "lexical unit",
        "in_corpora": 1,
    },
    {
        "sense": "zamek.2.n",
        "lemma": "zamek",
        "pos": "n",
        "variant": 2,
        "plwn_id": 11021,
        "definition": "mechanizm do zamykania drzwi.",
        "definition_source": "lexical unit",
        "in_corpora": 1,
    },
    {
        "sense": "starać_się.1.v",
        "lemma": "starać się",
        "pos": "v",
        "variant": 1,
        "plwn_id": 5,
        "definition": None,
        "definition_source": None,
        "in_corpora": 1,
    },
    {
        "sense": "kalisz.1.n",
        "lemma": "Kalisz",
        "pos": "n",
        "variant": 1,
        "plwn_id": 60235,
        "definition": "miasto w Polsce.",
        "definition_source": "lexical unit",
        "in_corpora": 1,
    },
]


def _sentence(sid: str, corpus: str, split: str, text: str, instances: list[Any]) -> dict[str, Any]:
    return {
        "id": sid,
        "corpus": corpus,
        "split": split,
        "text": text,
        "tokens": [],
        "instances": [
            {"id": f"{sid}.t{n:03d}", "target_span": span, "sense": sense}
            for n, (span, sense) in enumerate(instances)
        ],
    }


_FILES = {
    "senses/plwn45_senses.jsonl": _SENSES,
    "splits/train/kpwr.jsonl": [
        _sentence(
            "kpwr.a.s0000", "kpwr", "train", "Zamek stoi na wzgórzu.", [([0, 5], "zamek.1.n")]
        ),
    ],
    "splits/test/sherlock.jsonl": [
        _sentence(
            "sherlock.b.s0000",
            "sherlock",
            "test",
            "Staram się otworzyć zamek.",
            [([0, 10], "starać_się.1.v"), ([20, 25], "zamek.2.n")],
        ),
    ],
    "splits/test/kpwr-100.jsonl": [
        _sentence(
            "kpwr-100.c.s0000", "kpwr-100", "test", "Jadę do Kalisza.", [([8, 15], "kalisz.1.n")]
        ),
        _sentence("kpwr-100.c.s0001", "kpwr-100", "test", "Bez zakresu.", [(None, "zamek.1.n")]),
    ],
}


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


@pytest.fixture
def fixture_dir(tmp_path: Path) -> Path:
    root = tmp_path / "release"
    for name, rows in _FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_jsonl(rows), encoding="utf-8")
    return root


@pytest.fixture
def fixture_zip(tmp_path: Path) -> Path:
    path = tmp_path / "polish-wsd-v1.2.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("polish-wsd-v1.2/README.txt", "fixture")
        for name, rows in _FILES.items():
            archive.writestr(f"polish-wsd-v1.2/{name}", _jsonl(rows))
    return path


class TestLoad:
    def test_loads_every_labelled_word_of_the_test_split(self, fixture_dir: Path) -> None:
        mentions, senses, ground_truth = PolishWsdDataset(source=str(fixture_dir)).load()

        assert len(mentions) == 4
        assert {mention.properties["corpus"] for mention in mentions} == {"kpwr-100", "sherlock"}
        assert ("plwsd:sherlock.b.s0000.t001", "zamek.2.n") in ground_truth
        assert len(senses) == len(_SENSES)

    def test_mentions_carry_sense_lemma_span_and_pos(self, fixture_dir: Path) -> None:
        mentions, _, _ = PolishWsdDataset(source=str(fixture_dir)).load()
        by_id = {mention.id: mention for mention in mentions}

        multiword = by_id["plwsd:sherlock.b.s0000.t000"]
        assert multiword.labels == ["starać się"]
        assert multiword.context == ("Staram się otworzyć zamek.", 0, 10)
        assert multiword.properties["pos"] == "v"

    def test_mention_without_span_keeps_sentence_text_as_context(self, fixture_dir: Path) -> None:
        mentions, _, _ = PolishWsdDataset(source=str(fixture_dir)).load()
        by_id = {mention.id: mention for mention in mentions}

        assert by_id["plwsd:kpwr-100.c.s0001.t000"].context == "Bez zakresu."

    def test_senses_carry_polish_definitions(self, fixture_dir: Path) -> None:
        _, senses, _ = PolishWsdDataset(source=str(fixture_dir)).load()
        by_id = {sense.id: sense for sense in senses}

        assert by_id["zamek.2.n"].labels == ["zamek"]
        assert by_id["zamek.2.n"].description == ("mechanizm do zamykania drzwi.", "pl")
        assert by_id["zamek.2.n"].properties == {"pos": "n", "plwn_id": "11021"}
        assert by_id["starać_się.1.v"].description is None

    def test_every_gold_sense_is_in_the_inventory(self, fixture_dir: Path) -> None:
        _, senses, ground_truth = PolishWsdDataset(split="train", source=str(fixture_dir)).load()
        ids = {sense.id for sense in senses}

        assert ground_truth == [("plwsd:kpwr.a.s0000.t000", "zamek.1.n")]
        assert all(target in ids for _, target in ground_truth)

    def test_corpora_restricts_to_those_files(self, fixture_dir: Path) -> None:
        mentions, _, _ = PolishWsdDataset(corpora=["sherlock"], source=str(fixture_dir)).load()

        assert {mention.properties["corpus"] for mention in mentions} == {"sherlock"}

    def test_reads_the_release_zip(self, fixture_zip: Path) -> None:
        mentions, senses, ground_truth = PolishWsdDataset(source=str(fixture_zip)).load()

        assert len(mentions) == 4
        assert len(senses) == len(_SENSES)
        assert len(ground_truth) == 4

    def test_reads_the_release_zip_from_a_url(self, fixture_zip: Path) -> None:
        mentions, _, _ = PolishWsdDataset(source=fixture_zip.as_uri()).load()

        assert len(mentions) == 4

    def test_rejects_an_unknown_split(self) -> None:
        with pytest.raises(ValueError, match="split"):
            PolishWsdDataset(split="dev")
