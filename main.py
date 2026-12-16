"""CLI entry point for the Semantic RAG application.

Usage:
    python main.py                       # interactive chat
    python main.py -q "Who is the hero?" # single question
    python main.py --rebuild             # force re-index
    python main.py --show-chunks         # print retrieved passages too
    python main.py --check-config        # check local setup without loading models
"""
import argparse
import sys

from src import config


def print_result(answer, results, show_chunks):
    print(f"\nAnswer:\n{answer}\n")
    if not results:
        print("Sources: No matching passages found.\n")
        return

    print("Sources:")
    for chunk, score in results:
        page_start, page_end = chunk["page_start"], chunk["page_end"]
        pages = f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"
        print(f"  - {chunk['source']} {pages}  (similarity {score:.3f})")
        if show_chunks:
            print(f"      {chunk['text'][:300]}...")
    print()


def check_config() -> int:
    """Show configuration status without printing secrets or loading models."""
    pdfs = sorted(
        (path for path in config.DATA_DIR.glob("*") if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.lower(),
    ) if config.DATA_DIR.exists() else []

    print("Semantic RAG configuration check")
    print(f"Project directory: {config.BASE_DIR}")
    print(f".env file exists:  {config.ENV_FILE.exists()}")
    print(f"Groq API key:      {'configured' if config.GROQ_API_KEY else 'MISSING'}")
    print(f"Groq model:        {config.GROQ_MODEL}")
    print(f"Embedding model:   {config.EMBEDDING_MODEL}")
    print(f"PDF files found:   {len(pdfs)}")
    for pdf in pdfs:
        print(f"  - {pdf.name}")

    if not config.GROQ_API_KEY:
        print("\nAdd a newly generated key to .env: GROQ_API_KEY=your_key_here")
        return 1
    if not pdfs:
        print("\nAdd at least one PDF to the data folder.")
        return 1

    print("\nLocal configuration looks ready. This check does not contact Groq.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Semantic RAG over your PDF files")
    parser.add_argument("-q", "--question", help="Ask one question and exit")
    parser.add_argument("--rebuild", action="store_true", help="Force re-indexing")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--show-chunks", action="store_true")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Check .env and PDF configuration without loading models",
    )
    args = parser.parse_args()

    if args.check_config:
        return check_config()
    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")

    try:
        # Import the model-dependent pipeline only after the lightweight config check.
        from src.pipeline import RAGPipeline

        rag = RAGPipeline(rebuild=args.rebuild)
    except KeyboardInterrupt:
        print("\nStartup cancelled.")
        return 130

    if args.question:
        answer, results = rag.ask(args.question, args.top_k)
        print_result(answer, results, args.show_chunks)
        return 0

    print("\nAsk questions about your PDF. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        answer, results = rag.ask(question, args.top_k)
        print_result(answer, results, args.show_chunks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
