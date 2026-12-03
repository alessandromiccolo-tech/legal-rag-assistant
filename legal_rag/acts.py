"""Registry of the EU acts in the corpus."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Act:
    short: str
    celex: str
    name: str

    @property
    def url(self) -> str:
        return f"https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{self.celex}"


ACTS: dict[str, Act] = {
    a.short: a
    for a in [
        Act("GDPR", "32016R0679", "General Data Protection Regulation"),
        Act("AI_ACT", "32024R1689", "Artificial Intelligence Act"),
        Act("DSA", "32022R2065", "Digital Services Act"),
        Act("NIS2", "32022L2555", "NIS2 Directive"),
        Act("DATA_ACT", "32023R2854", "Data Act"),
    ]
}
