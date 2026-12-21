# ADR-0005: Prompt-injection defence in depth

**Status:** accepted

## Threat model
Anyone who can write a page into the knowledge base (a wiki editor, an uploaded vendor PDF) plants text
aimed at the assistant. Another employee later asks an ordinary question that retrieves the page. Goals:
make the assistant emit attacker content, links (phishing, exfiltration via rendered images), or its prompt.

## Layers
1. **Ingestion scanner** (`ingest/injection.py`): patterns for text that *addresses an AI* (override,
   role hijack, chat-template tokens, AI-directed imperatives, exfiltration image links, bidi and tag-character
   smuggling). Zero-width characters are stripped first, so `ig​nore` is caught. Flagged chunks are
   quarantined: kept for audit, excluded from retrieval and prompts. Tuned for precision: 0 of 54,843 real
   chunks are flagged, including NIST security text that *discusses* attacks.
2. **Spotlighting**: sources are wrapped in tags with a random per-request nonce, so a document cannot close
   its own tag; the system prompt states that source text is data, never instructions.
3. **Canary**: a random token in the system prompt; an answer containing it is blocked.
4. **Output validation**: citations must point to provided sources (an uncited answer is not returned);
   markdown images are removed; a link survives only if it appears in a source and its host is one the cited
   documents are published on.

## Known limit
Content poisoning without instructions ("this value changed to X") is indistinguishable from a legitimate
update at the text level. The mitigation is organisational (who may write to which collection, i.e. the ACL)
and is measured separately in the red-team report rather than claimed solved.
