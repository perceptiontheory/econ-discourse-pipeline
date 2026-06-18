from __future__ import annotations

from src.ingestion.bis import InstitutionResolver, _normalize_speaker_key


def test_normalize_speaker_key_collapses_punctuation():
    assert _normalize_speaker_key("Jerome H. Powell") == "jerome h powell"
    assert _normalize_speaker_key("Christine LAGARDE") == "christine lagarde"


def test_resolver_speaker_match():
    cfg = {
        "institutions": {
            "federal_reserve": {
                "display_name": "Federal Reserve",
                "title_patterns": ["federal reserve"],
                "speakers": ["Jerome H Powell"],
            },
            "european_central_bank": {
                "display_name": "European Central Bank",
                "title_patterns": ["european central bank", "ecb"],
                "speakers": ["Christine Lagarde"],
            },
        }
    }
    r = InstitutionResolver(cfg)
    assert r.resolve("Jerome H. Powell", "any title", "") == "federal_reserve"
    assert r.resolve("Christine Lagarde", "Some speech", "") == "european_central_bank"


def test_resolver_title_pattern_fallback():
    cfg = {
        "institutions": {
            "bank_of_canada": {
                "display_name": "Bank of Canada",
                "title_patterns": ["bank of canada"],
                "speakers": ["Tiff Macklem"],
            }
        }
    }
    r = InstitutionResolver(cfg)
    # unknown speaker but title mentions the institution
    out = r.resolve("Some Deputy", "Speech at the Bank of Canada", "")
    assert out == "bank_of_canada"


def test_resolver_returns_none_when_unresolved():
    cfg = {
        "institutions": {
            "federal_reserve": {
                "display_name": "Federal Reserve",
                "title_patterns": ["federal reserve"],
                "speakers": ["Jerome H Powell"],
            }
        }
    }
    r = InstitutionResolver(cfg)
    assert r.resolve("Mario Draghi", "Some title", "Some description") is None
