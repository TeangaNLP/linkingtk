"""Polish Word Sense Disambiguation dataset loader.

Loads the train/test splits of the
[Polish WSD Dataset](https://github.com/abens12/Polish-WSD-Dataset): the
seven manually sense-annotated corpora of CLARIN-PL's
[WSD Polish Datasets](https://huggingface.co/datasets/clarin-knext/wsd_polish_datasets)
(Janz et al., 2022), all tagged against
[plWordNet](https://plwordnet.pwr.wroc.pl/) 4.5, reorganised into a
train split (Składnica, WikiGLEX, EmoGLEX, Walenty, KPWr) and a test split
(KPWr-100, Sherlock) with repeated sentences removed and each labelled
word's character span added.

Unlike [SemCorDataset][linkingtk.datasets.semcor.SemCorDataset], ``dataset2``
is a materialized ``list[Entity]`` rather than a
[WnEntitySource][linkingtk.sources.wn.WnEntitySource]: `wn`'s only Polish
lexicon (``omw-pl``) has no definitions and isn't aligned to plWordNet 4.5,
so the release ships its own sense inventory instead -- every plWordNet 4.5
sense of every labelled lemma (not only the senses the corpora use), each
with its Polish definition where plWordNet has one. That keeps the candidate
side a fixed list, like [ToyWSDDataset][linkingtk.datasets.toy.ToyWSDDataset].

Sense ids are the corpora's own labels (e.g. ``"zamek.2.n"``: lemma
*zamek*, variant 2, noun). Each mention's ``labels`` is the lemma of its
gold sense label (``"starać_się.1.v"`` -> ``"starać się"``), the usual
all-words WSD setting where lemma and part of speech are given -- the same
dictionary form the inventory's senses carry, so
[ExactMatch][linkingtk.blocking.exact.ExactMatch] retrieves every sense of
that lemma as a candidate.
"""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

from linkingtk.core.entity import Entity
from linkingtk.datasets._util import fetch_cached
from linkingtk.datasets.base import DatasetLoader

_SOURCE = "https://github.com/abens12/Polish-WSD-Dataset/releases/download/v1.2/polish-wsd-v1.2.zip"
_SENSES_FILE = "senses/plwn45_senses.jsonl"
_SPLITS = ("train", "test")


def _read_archive(source: str, cache_dir: Path | None) -> dict[str, bytes]:
    """Every ``.jsonl`` member of the release, keyed by its path below the top folder.

    `source` is the release zip's URL, a local path to it, or a local
    directory with the same layout (``splits/<split>/*.jsonl``,
    ``senses/plwn45_senses.jsonl``) -- the last two let tests point at a
    tiny fixture instead of the real (38MB) release.
    """
    local = Path(source).expanduser()
    if local.is_dir():
        return {str(path.relative_to(local)): path.read_bytes() for path in local.rglob("*.jsonl")}
    data = local.read_bytes() if local.is_file() else fetch_cached(source, cache_dir)
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(BytesIO(data)) as archive:
        for name in archive.namelist():
            if name.endswith(".jsonl"):
                # drop the release's top folder ("polish-wsd-v1.2/")
                files[name.split("/", 1)[1]] = archive.read(name)
    return files


def _jsonl(data: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def _sense_lemma(sense: str) -> str:
    """``"starać_się.1.v"`` -> ``"starać się"``."""
    return sense.rsplit(".", 2)[0].replace("_", " ")


def _parse_senses(rows: list[dict[str, Any]]) -> list[Entity]:
    senses: list[Entity] = []
    for row in rows:
        properties = {"pos": row["pos"]}
        if row.get("plwn_id") is not None:
            properties["plwn_id"] = str(row["plwn_id"])
        definition = row.get("definition")
        senses.append(
            Entity(
                id=row["sense"],
                labels=[_sense_lemma(row["sense"])],
                description=(definition, "pl") if definition else None,
                properties=properties,
            )
        )
    return senses


def _parse_sentences(
    rows: list[dict[str, Any]], sense_ids: dict[str, str]
) -> tuple[list[Entity], list[tuple[str, str]]]:
    mentions: list[Entity] = []
    ground_truth: list[tuple[str, str]] = []
    for sentence in rows:
        text = sentence["text"]
        for instance in sentence["instances"]:
            mention_id = f"plwsd:{instance['id']}"
            span = instance.get("target_span")
            sense = instance["sense"]
            mentions.append(
                Entity(
                    id=mention_id,
                    labels=[_sense_lemma(sense)],
                    context=(text, span[0], span[1]) if span else text,
                    properties={"pos": sense.rsplit(".", 1)[1], "corpus": sentence["corpus"]},
                )
            )
            # the inventory matches the corpora's labels case-insensitively
            # (e.g. "kalisz.1.n" for plWordNet's "Kalisz"), so map through it
            ground_truth.append((mention_id, sense_ids.get(sense.lower(), sense)))
    return mentions, ground_truth


class PolishWsdDataset(DatasetLoader):
    """Polish all-words WSD against plWordNet 4.5, with Polish definitions.

    ``dataset1`` (mentions) carries ``context=(sentence_text, start, end)``
    for every labelled word of the chosen split (train: 160,630 in 39,420
    sentences; test: 17,084 in 2,341 sentences), with ``properties`` giving
    the gold part of speech (``n``/``v``/``a``/``r``) and source corpus.
    ``dataset2`` is the release's whole sense inventory (60,872 plWordNet
    4.5 senses), each with ``description=(definition, "pl")`` -- or
    ``None`` for the ~27% plWordNet gives no definition -- and
    ``properties`` ``pos`` and ``plwn_id`` (the plWordNet lexical unit id).

    The data keeps its corpora's licences (GPL-3.0, CC BY-SA 4.0, CC BY 4.0,
    plWordNet licence; see the release's ``LICENSES/``), and the
    definitions are plWordNet's, under the plWordNet licence.

    Args:
        split: ``"train"`` or ``"test"``.
        corpora: Restrict to these corpora of the split (e.g.
            ``["sherlock"]``) instead of all of them.
        source: The release zip's URL, a local path to it, or a local
            directory with the same layout -- used by tests to point at a
            tiny fixture instead of the real (38MB) release.
        cache_dir: Override for the download cache directory.
    """

    def __init__(
        self,
        split: str = "test",
        corpora: list[str] | None = None,
        source: str = _SOURCE,
        cache_dir: Path | None = None,
    ) -> None:
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
        self.split = split
        self.corpora = corpora
        self.source = source
        self.cache_dir = cache_dir

    def load(self) -> tuple[list[Entity], list[Entity], list[tuple[str, str]]]:
        files = _read_archive(self.source, self.cache_dir)
        senses = _parse_senses(_jsonl(files[_SENSES_FILE]))
        sense_ids = {sense.id.lower(): sense.id for sense in senses}

        prefix = f"splits/{self.split}/"
        names = sorted(name for name in files if name.startswith(prefix))
        if self.corpora is not None:
            names = [name for name in names if Path(name).stem in set(self.corpora)]

        mentions: list[Entity] = []
        ground_truth: list[tuple[str, str]] = []
        for name in names:
            corpus_mentions, corpus_ground_truth = _parse_sentences(_jsonl(files[name]), sense_ids)
            mentions.extend(corpus_mentions)
            ground_truth.extend(corpus_ground_truth)
        return mentions, senses, ground_truth
