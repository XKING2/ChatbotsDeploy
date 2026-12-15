"""Titik masuk pipeline retrieval. Class RetrievalPipeline disusun dari potongan di retrival/pipeline/."""

from retrival.chunk_retrieval import ChunkRetrieval
from retrival.context_understanding import ContextUnderstanding
from database.chroma_db import heading_collection
from retrival.pipeline.result_rows import ResultRowsMixin
from retrival.pipeline.assemble import AssembleMixin
from retrival.pipeline.rerank import RerankMixin
from retrival.pipeline.query_scope import QueryScopeMixin
from retrival.pipeline.facets import FacetMixin
from retrival.pipeline.global_scan import GlobalScanMixin
from retrival.pipeline.result_builders import ResultBuildersMixin
from retrival.pipeline.retrieve_flow import RetrieveFlowMixin
from retrival.pipeline.settings import RERANK_MODE  # noqa: F401 (dibaca modul lain)
from retrival.pipeline.settings import LLM_RERANK_ENABLED  # noqa: F401 (dibaca modul lain)
from retrival.pipeline.settings import LLM_RERANK_TOP_N  # noqa: F401 (dibaca modul lain)
from retrival.pipeline.settings import RERANK_TOP_N  # noqa: F401 (dibaca modul lain)



class RetrievalPipeline(
    ResultRowsMixin,
    AssembleMixin,
    RerankMixin,
    QueryScopeMixin,
    FacetMixin,
    GlobalScanMixin,
    ResultBuildersMixin,
    RetrieveFlowMixin,
):
    """Pipeline retrieval: gabungan potongan kecil di folder retrival/pipeline/ (lihat PETA_KODE.md)."""

    def __init__(self, context_engine=None, chunk_retrieval=None, rerank_generate=None):
        self._rerank_generate = rerank_generate   # fungsi generate(prompt)->str untuk rerank LLM
        self.context_engine = context_engine or ContextUnderstanding()
        self.chunk_retrieval = chunk_retrieval or ChunkRetrieval()
        self.heading_collection = heading_collection
        self.chunk_collection = self.chunk_retrieval.collection
        self._local_rerank_failed = False
        self._local_rerank_error = ""
        self._last_local_rerank_diagnostics = {}
