"""
Report Generator
----------------
Produces human-readable HTML and structured JSON reports from detection results.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.models.result import DetectionResult, MatchResult

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Generates detailed reports from DetectionResult objects.

    Output formats:
    - JSON  : Full machine-readable result with all scores and matches
    - HTML  : Visual report with highlighted matching passages
    - Text  : Plain-text summary for CLI output
    """

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_json(self, result: DetectionResult, filename: Optional[str] = None) -> str:
        """Export full result to JSON."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"report_{timestamp}.json"

        output_path = self.output_dir / filename

        full_data = {
            **result.summary(),
            "matches": [
                {
                    "source_start_word": m.source_start_word,
                    "source_end_word": m.source_end_word,
                    "reference_start_word": m.reference_start_word,
                    "reference_end_word": m.reference_end_word,
                    "source_length": m.source_length,
                    "source_snippet": m.source_snippet,
                    "reference_snippet": m.reference_snippet,
                    "source_context": m.source_context,
                    "reference_context": m.reference_context,
                    "match_similarity": m.match_similarity,
                }
                for m in result.matches
            ]
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(full_data, f, indent=2, ensure_ascii=False)

        logger.info("JSON report saved: %s", output_path)
        return str(output_path)

    def generate_html(self, result: DetectionResult, filename: Optional[str] = None) -> str:
        """Generate a visual HTML report with styled match highlighting."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"report_{timestamp}.html"

        output_path = self.output_dir / filename
        html = self._build_html(result)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)

        logger.info("HTML report saved: %s", output_path)
        return str(output_path)

    def generate_text(self, result: DetectionResult) -> str:
        """Generate a plain-text summary."""
        lines = [
            "=" * 70,
            "  PLAGIARISM DETECTION REPORT",
            "=" * 70,
            f"  Source    : {result.source_name}",
            f"  Reference : {result.reference_name}",
            f"  Timestamp : {result.timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
            "-" * 70,
            f"  VERDICT   : {result.verdict}",
            f"  Overall Score        : {result.overall_percentage:.1f}%",
            f"  Plagiarism Coverage  : {result.plagiarism_percentage:.1f}%",
            f"  Matching Passages    : {len(result.matches)}",
            "-" * 70,
            "  SCORE BREAKDOWN:",
            f"    Fingerprint (MinHash) : {result.fingerprint_score * 100:.1f}%",
            f"    TF-IDF Cosine         : {result.similarity_scores.tfidf_cosine * 100:.1f}%",
            f"    N-gram Overlap        : {result.similarity_scores.ngram_score * 100:.1f}%",
            f"    Semantic (Embedding)  : {result.similarity_scores.embedding_score * 100:.1f}%",
            f"    Combined Semantic     : {result.similarity_scores.semantic_score * 100:.1f}%",
            "-" * 70,
        ]

        if result.matches:
            lines.append("  MATCHING PASSAGES:")
            for i, match in enumerate(result.matches[:10], 1):  # Show top 10
                lines += [
                    f"\n  Match #{i} ({match.source_length} words, "
                    f"similarity={match.match_similarity*100:.0f}%)",
                    f"  Source    : ...{match.source_snippet[:120]}...",
                    f"  Reference : ...{match.reference_snippet[:120]}...",
                ]
            if len(result.matches) > 10:
                lines.append(f"\n  ... and {len(result.matches) - 10} more matches.")
        else:
            lines.append("  No significant matching passages found.")

        lines += [
            "-" * 70,
            f"  Processing time: {result.processing_time_seconds:.3f}s",
            "=" * 70,
        ]

        return "\n".join(lines)

    def _build_html(self, result: DetectionResult) -> str:
        """Build full HTML document for the report."""
        verdict_color = {
            "HIGH_SIMILARITY": "#e74c3c",
            "MEDIUM_SIMILARITY": "#e67e22",
            "LOW_SIMILARITY": "#f39c12",
            "ORIGINAL": "#27ae60",
        }.get(result.verdict, "#95a5a6")

        score_pct = result.overall_percentage
        matches_html = self._build_matches_html(result.matches)

        scores = result.similarity_scores

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Plagiarism Report — {result.source_name}</title>
<style>
  :root {{
    --bg: #f5f6fa; --card: #ffffff; --text: #2d3436;
    --accent: {verdict_color}; --border: #dfe6e9;
    --match-src: #ffeaa7; --match-ref: #74b9ff;
    --code-bg: #f0f0f0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif;
          background: var(--bg); color: var(--text); padding: 24px; }}
  .container {{ max-width: 960px; margin: 0 auto; }}
  h1 {{ font-size: 1.8rem; margin-bottom: 4px; }}
  .subtitle {{ color: #636e72; margin-bottom: 24px; font-size: 0.9rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border);
           border-radius: 12px; padding: 24px; margin-bottom: 20px;
           box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
  .verdict-badge {{
    display: inline-block; padding: 6px 18px; border-radius: 999px;
    background: {verdict_color}; color: white; font-weight: 700;
    font-size: 1rem; margin-bottom: 16px; letter-spacing: 0.5px;
  }}
  .score-big {{ font-size: 3rem; font-weight: 800; color: {verdict_color}; }}
  .score-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
                 gap: 12px; margin-top: 16px; }}
  .score-item {{ background: var(--bg); border-radius: 8px; padding: 12px; }}
  .score-item label {{ font-size: 0.75rem; text-transform: uppercase;
                       letter-spacing: 0.5px; color: #636e72; }}
  .score-item .val {{ font-size: 1.4rem; font-weight: 700; }}
  .bar-wrap {{ background: #ecf0f1; border-radius: 999px; height: 10px;
               overflow: hidden; margin-top: 4px; }}
  .bar {{ height: 100%; border-radius: 999px; transition: width 0.5s;
          background: linear-gradient(90deg, {verdict_color}aa, {verdict_color}); }}
  .match-card {{ border: 1px solid var(--border); border-radius: 8px;
                 margin-bottom: 16px; overflow: hidden; }}
  .match-header {{ background: #f0f0f0; padding: 8px 14px; font-size: 0.8rem;
                   font-weight: 600; color: #636e72; }}
  .match-body {{ display: grid; grid-template-columns: 1fr 1fr; }}
  .match-col {{ padding: 14px; font-size: 0.88rem; line-height: 1.6; }}
  .match-col:first-child {{ border-right: 1px solid var(--border);
                             background: #fffbec; }}
  .match-col:last-child {{ background: #eff6ff; }}
  .col-label {{ font-size: 0.7rem; text-transform: uppercase;
                letter-spacing: 0.5px; color: #636e72; margin-bottom: 4px; }}
  .highlight {{ background: #ffd32a; border-radius: 3px; padding: 1px 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ background: var(--bg); font-weight: 600; }}
  @media (max-width: 600px) {{
    .match-body {{ grid-template-columns: 1fr; }}
    .match-col:first-child {{ border-right: none; border-bottom: 1px solid var(--border); }}
  }}
</style>
</head>
<body>
<div class="container">
  <h1>📋 Plagiarism Detection Report</h1>
  <p class="subtitle">Generated {result.timestamp.strftime('%Y-%m-%d at %H:%M:%S')} &mdash;
     Processed in {result.processing_time_seconds:.3f}s</p>

  <div class="card">
    <div class="verdict-badge">{result.verdict.replace("_", " ")}</div>
    <div class="score-big">{score_pct:.1f}%</div>
    <p style="color:#636e72;margin-top:4px">Overall similarity score</p>

    <div class="score-grid">
      {self._score_item("Fingerprint", result.fingerprint_score)}
      {self._score_item("TF-IDF Cosine", scores.tfidf_cosine)}
      {self._score_item("N-gram Overlap", scores.ngram_score)}
      {self._score_item("Semantic", scores.semantic_score)}
      {self._score_item("Embedding", scores.embedding_score)}
      {self._score_item("Coverage", result.plagiarism_percentage/100)}
    </div>
  </div>

  <div class="card">
    <h2 style="margin-bottom:16px">📄 Document Info</h2>
    <table>
      <tr><th>Property</th><th>Source</th><th>Reference</th></tr>
      <tr><td>Name</td><td>{result.source_name}</td><td>{result.reference_name}</td></tr>
      <tr><td>Word Count</td><td>{result.source_word_count:,}</td>
          <td>{result.reference_word_count:,}</td></tr>
      <tr><td>Matched Words</td><td colspan="2">{result.matched_word_count:,}
          ({result.plagiarism_percentage:.1f}% of source)</td></tr>
      <tr><td>Matching Passages</td><td colspan="2">{len(result.matches)}</td></tr>
    </table>
  </div>

  {"" if not result.matches else f'''
  <div class="card">
    <h2 style="margin-bottom:16px">🔍 Matching Passages ({len(result.matches)} found)</h2>
    {matches_html}
  </div>
  '''}
</div>
</body>
</html>"""

    def _score_item(self, label: str, value: float) -> str:
        pct = min(value * 100, 100)
        return f"""<div class="score-item">
      <label>{label}</label>
      <div class="val">{pct:.1f}%</div>
      <div class="bar-wrap"><div class="bar" style="width:{pct}%"></div></div>
    </div>"""

    def _build_matches_html(self, matches: list[MatchResult]) -> str:
        if not matches:
            return "<p>No matching passages found.</p>"
        parts = []
        for i, match in enumerate(matches[:25], 1):  # Cap at 25 for HTML size
            parts.append(f"""
<div class="match-card">
  <div class="match-header">
    Match #{i} &mdash; {match.source_length} words matched
    &mdash; Local similarity: {match.match_similarity*100:.0f}%
  </div>
  <div class="match-body">
    <div class="match-col">
      <div class="col-label">Source</div>
      <span class="highlight">{match.source_snippet[:300]}</span>
    </div>
    <div class="match-col">
      <div class="col-label">Reference</div>
      <span class="highlight">{match.reference_snippet[:300]}</span>
    </div>
  </div>
</div>""")
        return "\n".join(parts)
