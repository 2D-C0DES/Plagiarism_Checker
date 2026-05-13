"""
CLI — Plagiarism Detector
--------------------------
Command-line interface for the plagiarism detection system.

Usage:
    python cli.py compare --source doc1.txt --reference doc2.txt
    python cli.py compare --source-text "..." --reference-text "..."
    python cli.py corpus-check --source doc.txt --corpus-dir ./docs/
    python cli.py serve          (start API server)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from src.core.detector import PlagiarismDetector, DetectorConfig
from src.utils.corpus import CorpusManager
from src.utils.report import ReportGenerator


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )


def read_file(path: str) -> str:
    p = Path(path)
    if not p.exists():
        print(f"[ERROR] File not found: {path}", file=sys.stderr)
        sys.exit(1)
    return p.read_text(encoding="utf-8", errors="replace")


def cmd_compare(args):
    """Compare two texts or files."""
    # Resolve texts
    if args.source:
        source_text = read_file(args.source)
        source_name = Path(args.source).name
    elif args.source_text:
        source_text = args.source_text
        source_name = "Source"
    else:
        print("[ERROR] Provide --source (file) or --source-text", file=sys.stderr)
        sys.exit(1)

    if args.reference:
        ref_text = read_file(args.reference)
        ref_name = Path(args.reference).name
    elif args.reference_text:
        ref_text = args.reference_text
        ref_name = "Reference"
    else:
        print("[ERROR] Provide --reference (file) or --reference-text", file=sys.stderr)
        sys.exit(1)

    # Build detector
    config = DetectorConfig(
        enable_semantic=not args.no_semantic,
        enable_paraphrase_detection=not args.no_paraphrase,
    )
    detector = PlagiarismDetector(config)
    reporter = ReportGenerator(output_dir=args.output_dir)

    print(f"\n🔍 Analyzing: '{source_name}' vs '{ref_name}'...\n")
    result = detector.detect(source_text, ref_text, source_name, ref_name)

    # Print text report
    print(reporter.generate_text(result))

    # Save reports
    if args.json or args.save_all:
        path = reporter.generate_json(result)
        print(f"\n📄 JSON report: {path}")

    if args.html or args.save_all:
        path = reporter.generate_html(result)
        print(f"🌐 HTML report: {path}")


def cmd_corpus_check(args):
    """Check source against a corpus directory."""
    if args.source:
        source_text = read_file(args.source)
        source_name = Path(args.source).name
    else:
        source_text = args.source_text
        source_name = "Source"

    corpus = CorpusManager()
    loaded = corpus.load_directory(args.corpus_dir)
    if loaded == 0:
        print(f"[ERROR] No documents loaded from '{args.corpus_dir}'", file=sys.stderr)
        sys.exit(1)

    print(f"📚 Corpus: {loaded} documents loaded from '{args.corpus_dir}'")

    config = DetectorConfig(
        enable_semantic=not args.no_semantic,
        enable_paraphrase_detection=not args.no_paraphrase,
    )
    detector = PlagiarismDetector(config)
    detector.corpus_manager = corpus

    print(f"🔍 Checking '{source_name}' against corpus...\n")
    results = detector.detect_against_corpus(source_text, source_name, top_k=args.top_k)

    reporter = ReportGenerator(output_dir=args.output_dir)
    for i, result in enumerate(results, 1):
        print(f"{'─'*60}")
        print(f"Rank #{i}: {result.reference_name}")
        print(f"  Score   : {result.overall_percentage:.1f}%  ({result.verdict})")
        print(f"  Matches : {len(result.matches)}")

    if args.html or args.save_all:
        for result in results:
            path = reporter.generate_html(result)
            print(f"\n🌐 Report: {path}")


def cmd_serve(args):
    """Start the FastAPI server."""
    try:
        import uvicorn
    except ImportError:
        print("[ERROR] uvicorn not installed. Run: pip install uvicorn", file=sys.stderr)
        sys.exit(1)

    print(f"🚀 Starting Plagiarism Detector API on http://{args.host}:{args.port}")
    print(f"   Docs: http://{args.host}:{args.port}/docs\n")
    import uvicorn
    uvicorn.run(
        "src.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )


def main():
    parser = argparse.ArgumentParser(
        prog="plagiarism-detector",
        description="Multi-strategy plagiarism detection system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py compare --source essay.txt --reference paper.txt --html
  python cli.py compare --source essay.txt --reference paper.txt --save-all
  python cli.py corpus-check --source essay.txt --corpus-dir ./corpus/
  python cli.py serve --port 8080
        """
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- compare ---
    p_compare = subparsers.add_parser("compare", help="Compare two texts/files")
    p_compare.add_argument("--source", help="Path to source file")
    p_compare.add_argument("--source-text", help="Source text as string")
    p_compare.add_argument("--reference", help="Path to reference file")
    p_compare.add_argument("--reference-text", help="Reference text as string")
    p_compare.add_argument("--no-semantic", action="store_true",
                           help="Disable semantic similarity")
    p_compare.add_argument("--no-paraphrase", action="store_true",
                           help="Disable paraphrase detection (faster)")
    p_compare.add_argument("--json", action="store_true", help="Save JSON report")
    p_compare.add_argument("--html", action="store_true", help="Save HTML report")
    p_compare.add_argument("--save-all", action="store_true",
                           help="Save all report formats")
    p_compare.add_argument("--output-dir", default="reports",
                           help="Report output directory (default: reports/)")
    p_compare.set_defaults(func=cmd_compare)

    # --- corpus-check ---
    p_corpus = subparsers.add_parser(
        "corpus-check", help="Check source against a corpus directory"
    )
    p_corpus.add_argument("--source", help="Path to source file")
    p_corpus.add_argument("--source-text", help="Source text as string")
    p_corpus.add_argument("--corpus-dir", required=True,
                          help="Directory containing reference documents")
    p_corpus.add_argument("--top-k", type=int, default=5,
                          help="Number of top matches to show (default: 5)")
    p_corpus.add_argument("--no-semantic", action="store_true")
    p_corpus.add_argument("--no-paraphrase", action="store_true")
    p_corpus.add_argument("--html", action="store_true")
    p_corpus.add_argument("--save-all", action="store_true")
    p_corpus.add_argument("--output-dir", default="reports")
    p_corpus.set_defaults(func=cmd_corpus_check)

    # --- serve ---
    p_serve = subparsers.add_parser("serve", help="Start the REST API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true",
                         help="Auto-reload on code changes (dev mode)")
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    setup_logging(args.verbose)
    args.func(args)


if __name__ == "__main__":
    main()
