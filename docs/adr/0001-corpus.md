# ADR-0001: A real, public corpus as the enterprise stand-in

**Status:** accepted

## Context
A RAG benchmark built on toy or synthetic documents proves little: real documents have running headers,
tables, API reference layouts, template placeholders, cross-references and near-duplicate boilerplate.
Internal company documents cannot be published.

## Decision
Use ~1,080 real public documents in the three formats an enterprise actually stores, each source mapped to
a department-like ACL group:

| Source | Format | Docs | Group(s) | Licence |
|---|---|---:|---|---|
| Python 3.15 documentation | HTML | 538 | engineering | PSF |
| IETF RFC 9000-9499 | HTML | 498 | engineering, network | IETF Trust |
| NIST SP 800 series | PDF | 43 | security | public domain |
| FedRAMP Rev. 5 templates | DOCX | 7 | compliance, security | public domain |

`config/corpus.yaml` lists every URL; `ragintel corpus fetch` downloads them and records a SHA-256 per file
in `data/raw/manifest.json`, so a run can be reproduced byte for byte. The corpus itself is not committed.

## Consequences
- The DOCX share is small (7 files, ~1,450 chunks): public DOCX is rare. The parser is covered by tests on
  generated DOCX as well.
- FedRAMP templates contain `<Insert CSP Name>` placeholders; questions over them test template-style text.
