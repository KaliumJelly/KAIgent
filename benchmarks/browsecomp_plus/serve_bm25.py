"""用独立环境的 Python 启动官方检索服务，不改官方文件。由 retrieval.py 启动，不用手动运行。

官方的 searchers/__init__.py 会无条件导入 faiss_searcher，它需要 faiss 和 tevatron；BM25 用不到，这里换成空模块。

和官方唯一的不同是摘要：官方总是截取文档开头的 512 个 token，这里从和搜索词最匹配的位置开始截取。
搜到哪些文档、怎么排序、返回哪些字段都不变。
"""
import os
import runpy
import sys
import types

from snippet import best_excerpt
from transformers import AutoTokenizer

SNIPPET_TOKENS = 512
PREFIX_CHARS = 20_000

sys.dont_write_bytecode = True  # 不在官方仓库里留下 __pycache__
os.environ["FASTMCP_HOST"] = "127.0.0.1"

stub = types.ModuleType("searchers.faiss_searcher")
stub.FaissSearcher = type("FaissSearcher", (), {})
stub.ReasonIrSearcher = type("ReasonIrSearcher", (), {})
sys.modules["searchers.faiss_searcher"] = stub



class PrefixTokenizer:
    """官方每次搜索都把整篇文档分词，再截取前 512 个 token，长文档要一秒左右，多题并发时会堵住。

    这里只分词开头一段，截出来的摘要不变；开头一段不够长时，仍然分词整篇。
    """

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def encode(self, text, **options):
        if len(text) > PREFIX_CHARS:
            tokens = self._tokenizer.encode(text[:PREFIX_CHARS], **options)
            if len(tokens) > 2 * SNIPPET_TOKENS:
                return tokens
        return self._tokenizer.encode(text, **options)

    def decode(self, tokens, **options):
        return self._tokenizer.decode(tokens, **options)


load_tokenizer = AutoTokenizer.from_pretrained
AutoTokenizer.from_pretrained = lambda name: PrefixTokenizer(load_tokenizer(name))

server = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(server)))

from searchers.bm25_searcher import BM25Searcher  # noqa: E402

official_search = BM25Searcher.search


def search(self, query, k=10):
    """官方代码会从 text 的开头截取摘要，所以把 text 换成从最匹配的位置开始。"""
    return [{**hit, "text": best_excerpt(hit["text"], query)} for hit in official_search(self, query, k)]


BM25Searcher.search = search
runpy.run_path(server, run_name="__main__")
