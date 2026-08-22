"""Self-contained static HTML packet for human relevance labelling."""

from __future__ import annotations

import html
import json

from .models import BenchmarkPool, PooledCandidate

_DIRECT_SUPPORT_RULE = (
    "Mark Relevant only when the paper contains a method, result, comparison, or evidence "
    "that materially answers the research question. Topical similarity alone is not relevant."
)


def render_label_packet(pool: BenchmarkPool) -> str:
    """Render all pooled candidates into one local, network-free labelling page."""
    query_text = {query.query_id: query.text for query in pool.queries}
    grouped: dict[str, list[PooledCandidate]] = {query.query_id: [] for query in pool.queries}
    for candidate in pool.candidates:
        grouped[candidate.query_id].append(candidate)

    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        "<title>Vespa retrieval relevance labels</title>",
        (
            "<style>"
            "body{font-family:system-ui,sans-serif;line-height:1.45;max-width:72rem;margin:2rem auto;padding:0 1rem;}"
            "article{border-top:1px solid #ccc;padding:1rem 0;}"
            ".candidate{border:1px solid #ddd;border-radius:.4rem;margin:.75rem 0;padding:.75rem;}"
            ".passage{background:#f5f5f5;padding:.5rem;white-space:pre-wrap;}"
            ".meta{color:#555;font-size:.9rem;}button{padding:.5rem .8rem;}"
            "</style></head><body>"
        ),
        "<h1>Vespa retrieval relevance labels</h1>",
        f"<p><strong>Rule:</strong> {_escape(_DIRECT_SUPPORT_RULE)}</p>",
        f"<p>Snapshot: <code>{_escape(pool.snapshot.snapshot_id)}</code></p>",
        (
            '<p><span id="labelled">0</span>/<span id="total">0</span> candidates labelled. '
            '<button id="download" type="button" disabled>Download qrels.jsonl</button></p>'
        ),
    ]
    packet_candidates: list[dict[str, str | int]] = []
    index = 0
    for query in pool.queries:
        parts.append(
            f"<article><h2>{_escape(query.query_id)}</h2><p>{_escape(query_text[query.query_id])}</p>"
        )
        for candidate in grouped[query.query_id]:
            parts.append(_candidate_html(candidate, index))
            packet_candidates.append(
                {
                    "index": index,
                    "query_id": candidate.query_id,
                    "versioned_id": candidate.versioned_id,
                    "snapshot_id": pool.snapshot.snapshot_id,
                }
            )
            index += 1
        parts.append("</article>")

    packet_json = json.dumps(packet_candidates, separators=(",", ":"))
    safe_packet_json = (
        packet_json.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    parts.extend(
        [
            f'<script id="packet-data" type="application/json">{safe_packet_json}</script>',
            (
                "<script>"
                "const candidates=JSON.parse(document.getElementById('packet-data').textContent);"
                "const labelled=document.getElementById('labelled');"
                "const total=document.getElementById('total');"
                "const download=document.getElementById('download');"
                "total.textContent=String(candidates.length);"
                "function selected(){return candidates.filter(c=>document.querySelector(`input[name=judgement-${c.index}]:checked`));}"
                "function update(){const count=selected().length;labelled.textContent=String(count);download.disabled=count!==candidates.length;}"
                "document.addEventListener('change',update);"
                "download.addEventListener('click',()=>{"
                "const rows=selected().sort((a,b)=>a.query_id.localeCompare(b.query_id)||a.versioned_id.localeCompare(b.versioned_id)).map(c=>JSON.stringify({...c,relevance:Number(document.querySelector(`input[name=judgement-${c.index}]:checked`).value)}));"
                "const blob=new Blob([rows.join('\\n')+'\\n'],{type:'application/x-ndjson'});"
                "const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='qrels.jsonl';link.click();URL.revokeObjectURL(link.href);"
                "});"
                "</script></body></html>"
            ),
        ]
    )
    return "".join(parts)


def _candidate_html(candidate: PooledCandidate, index: int) -> str:
    authors = ", ".join(candidate.authors) or "Unknown authors"
    categories = ", ".join(candidate.categories) or "Uncategorised"
    passages = "".join(
        f'<div class="passage"><strong>{_escape(passage.section_path)}</strong>\n{_escape(passage.text)}</div>'
        for passage in candidate.passages
    )
    return (
        '<section class="candidate">'
        f"<h3>{_escape(candidate.title)}</h3>"
        f'<p class="meta">{_escape(candidate.versioned_id)} · {_escape(authors)} · {_escape(categories)} · '
        f"retrieved by {_escape(', '.join(candidate.modes))}</p>"
        f"{passages}"
        f'<p><label><input type="radio" name="judgement-{index}" value="1"> Relevant</label> '
        f'<label><input type="radio" name="judgement-{index}" value="0"> Not relevant</label></p>'
        "</section>"
    )


def _escape(value: str) -> str:
    return html.escape(value, quote=True)


__all__ = ["render_label_packet"]
