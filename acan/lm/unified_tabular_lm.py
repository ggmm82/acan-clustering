"""The unified tabular text model: ``TabularNextTokenModel`` with a shorter constructor.

Kept as the explicit name of the single engine (see ``acan.lm.tabular_lm``): text is a causal table for
the tabular ``ConceptModel``, no second model and no n-gram table.
"""
from .tabular_lm import TabularNextTokenModel


class UnifiedTabularLM(TabularNextTokenModel):
    """Unified ACAN 12 model: the tabular ``ConceptModel`` applied to the causal table of a text."""

    def __init__(self, vocabulary, eos=0, embed_dim=32, seed=0, max_concepts=512,
                 decode_temperature=1.0, covariance=False, chunk_rows=8192, **options):
        super().__init__(vocabulary, eos=eos, embed_dim=embed_dim, seed=seed, max_concepts=max_concepts,
                         decode_temperature=decode_temperature, covariance=covariance,
                         chunk_rows=chunk_rows, multiview=True, **options)
