from __future__ import annotations

from typing import FrozenSet


LABEL_STOPWORDS: FrozenSet[str] = frozenset(
    {
        # Articles / conjunctions / prepositions
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "for", "from", "has", "have", "had", "in", "into", "is", "it", "its",
        "of", "on", "or", "so", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "those", "to", "too", "was", "were", "with",
        # Pronouns
        "he", "her", "hers", "him", "his", "i", "me", "my", "our", "ours",
        "she", "we", "you", "your", "yours",
        # Common case-note boilerplate verbs / filler
        "noted", "reported", "discussed", "reviewed", "updated", "contacted",
        "advised", "confirmed", "informed", "requested", "stated",
        "telephone", "phone", "call", "called", "email", "emailed", "letter",
        "message", "voicemail",
    }
)