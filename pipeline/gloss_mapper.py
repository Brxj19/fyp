from __future__ import annotations

import json
from pathlib import Path

import spacy

DROP_POS = {"DET", "AUX", "ADP", "PART", "PUNCT", "SPACE"}


class GlossMapper:
    def __init__(self, vocab_path: str = "data/vocab.json", model_name: str = "en_core_web_sm") -> None:
        self.nlp = spacy.load(model_name)
        with Path(vocab_path).open("r", encoding="utf-8") as handle:
            self.vocab: dict[str, int] = json.load(handle)

    def map_text(self, text: str) -> dict[str, list]:
        doc = self.nlp(text)
        glosses: list[str] = []
        token_ids: list[int] = []
        skipped: list[str] = []

        for token in doc:
            if token.pos_ in DROP_POS or token.is_stop:
                continue
            lemma = token.lemma_.strip().lower()
            if not lemma:
                continue
            if lemma in self.vocab:
                glosses.append(lemma)
                token_ids.append(self.vocab[lemma])
            else:
                skipped.append(token.text)

        return {"glosses": glosses, "token_ids": token_ids, "skipped": skipped}
