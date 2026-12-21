from __future__ import annotations

from itertools import pairwise

from hypothesis import given, settings
from hypothesis import strategies as st

from ragintel.corpus.sources import DocFormat
from ragintel.domain import Block, BlockKind, ParsedDocument
from ragintel.ingest.chunking import ChunkerConfig, FixedChunker, StructureChunker, count_tokens

CFG = ChunkerConfig(target_tokens=40, max_tokens=60, overlap_tokens=12, min_tokens=6)


def doc(blocks: list[Block]) -> ParsedDocument:
    return ParsedDocument(
        doc_id="d:1",
        source_id="d",
        title="T",
        format=DocFormat.HTML,
        url="u",
        sha256="0",
        acl=("g",),
        blocks=tuple(blocks),
    )


def sentences(n: int, prefix: str) -> str:
    return " ".join(f"{prefix} sentence number {i} has a few words." for i in range(n))


def test_chunks_never_cross_sections() -> None:
    blocks = [
        Block(text=sentences(12, "Alpha"), heading_path=("A",)),
        Block(text=sentences(12, "Beta"), heading_path=("B",)),
    ]
    chunks = StructureChunker(CFG).chunk(doc(blocks))
    for c in chunks:
        assert not ("Alpha" in c.text and "Beta" in c.text)
        assert c.heading_path in {("A",), ("B",)}


def test_overlap_is_whole_sentences_from_previous_chunk() -> None:
    chunks = StructureChunker(CFG).chunk(doc([Block(text=sentences(20, "Gamma"), heading_path=("A",))]))
    assert len(chunks) > 2
    for prev, cur in pairwise(chunks):
        overlap = cur.text.split("\n\n")[0]
        assert prev.text.endswith(overlap)
        assert overlap.endswith(".")  # whole sentences only


def test_small_sections_are_merged_with_heading_kept_inline() -> None:
    blocks = [
        Block(text="Short intro.", heading_path=("Doc", "Intro")),
        Block(text="Tiny.", heading_path=("Doc", "Scope")),
    ]
    chunks = StructureChunker(CFG).chunk(doc(blocks))
    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Doc",)
    assert "Scope\nTiny." in chunks[0].text


def test_code_blocks_split_on_lines_not_mid_line() -> None:
    code = "\n".join(f"value_{i} = compute({i}, option=True)" for i in range(40))
    chunks = StructureChunker(CFG).chunk(doc([Block(text=code, heading_path=("A",), kind=BlockKind.CODE)]))
    for c in chunks:
        for line in c.text.split("\n"):
            assert line.startswith("value_")


def test_pages_tracked() -> None:
    blocks = [
        Block(text=sentences(1, "P"), heading_path=("A",), page=3),
        Block(text=sentences(1, "Q"), heading_path=("A",), page=4),
    ]
    c = StructureChunker(CFG).chunk(doc(blocks))[0]
    assert (c.page_start, c.page_end) == (3, 4)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(st.sampled_from(["A", "B", "C"]), st.text(min_size=1, max_size=600)), min_size=1, max_size=8
    )
)
def test_property_token_budget_and_no_lost_words(parts: list[tuple[str, str]]) -> None:
    blocks = [Block(text=t, heading_path=(h,)) for h, t in parts if t.strip()]
    chunks = StructureChunker(CFG).chunk(doc(blocks))
    assert all(c.n_tokens <= CFG.max_tokens for c in chunks)
    chunk_words = {w for c in chunks for w in c.text.split()}
    stream = "".join("".join(c.text.split()) for c in chunks)
    for b in blocks:
        for w in b.text.split():
            if count_tokens(w) > CFG.max_tokens:
                assert w in stream  # an over-long run is cut across chunks, but no character is lost
            else:
                assert w in chunk_words or any(w in cw for cw in chunk_words)


def test_overlong_word_is_cut_to_the_budget() -> None:
    word = "-" * 200 + "x" * 5
    chunks = StructureChunker(CFG).chunk(doc([Block(text=word, heading_path=("A",))]))
    assert all(c.n_tokens <= CFG.max_tokens for c in chunks)
    assert "".join("".join(c.text.split()) for c in chunks) == word
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_fixed_chunker_covers_document_with_overlap() -> None:
    text = " ".join(f"w{i}" for i in range(500))
    chunks = FixedChunker(CFG).chunk(doc([Block(text=text, heading_path=("A",))]))
    words = [w for c in chunks for w in c.text.split()]
    assert set(words) == set(text.split())
    assert len(words) > 500  # overlap
    assert all(c.heading_path == () for c in chunks)
    assert all(count_tokens(c.text) <= CFG.max_tokens for c in chunks)
