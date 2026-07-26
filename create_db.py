from pathlib import Path
import shutil

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


PDF_DIRECTORY = "sample_pdf"
DATABASE_DIRECTORY = "chroma_db"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


def load_company_pdfs(
    documents_directory: str
) -> list:
    """
    指定フォルダ内のPDFをすべて読み込む。
    """

    folder_path = Path(
        documents_directory
    )

    if not folder_path.exists():
        raise FileNotFoundError(
            f"フォルダが見つかりません: {folder_path}"
        )

    if not folder_path.is_dir():
        raise NotADirectoryError(
            f"フォルダではありません: {folder_path}"
        )

    pdf_files = [
        file
        for file in folder_path.iterdir()
        if file.is_file()
        and file.suffix.lower() == ".pdf"
    ]

    pdf_files.sort(
        key=lambda file: file.name
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"PDFが見つかりません: {folder_path}"
        )

    all_pages = []

    print(
        f"PDFファイル数: {len(pdf_files)}"
    )

    for pdf_file in pdf_files:
        print(
            f"\n読み込み中: {pdf_file.name}"
        )

        try:
            loader = PyPDFLoader(
                str(pdf_file)
            )

            pages = loader.load()

        except Exception as error:
            print(
                f"読み込み失敗: {pdf_file.name}"
            )
            print(
                f"理由: {error}"
            )
            continue

        valid_page_count = 0

        for page in pages:
            if not page.page_content.strip():
                continue

            page.metadata["source_file"] = (
                pdf_file.name
            )

            page.metadata["source_path"] = (
                str(pdf_file)
            )

            all_pages.append(
                page
            )

            valid_page_count += 1

        print(
            f"読み込み完了: "
            f"{valid_page_count}ページ"
        )

    if not all_pages:
        raise ValueError(
            "読み込める文字情報がありませんでした。"
        )

    print(
        f"\n全PDFの合計ページ数: "
        f"{len(all_pages)}"
    )

    return all_pages


def split_documents(
    pages: list
) -> list:
    """
    読み込んだ文章をチャンクに分割する。
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(
        pages
    )

    print(
        f"\nチャンク数: {len(chunks)}"
    )

    return chunks


def create_database(
    chunks: list
) -> None:
    """
    Chromaデータベースを作成する。
    """

    database_path = Path(
        DATABASE_DIRECTORY
    )

    if database_path.exists():
        print(
            "\n以前のデータベースを削除します。"
        )

        shutil.rmtree(
            database_path
        )

    print(
        "\nEmbeddingモデルを読み込みます。"
    )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DATABASE_DIRECTORY
    )

    print(
        "\nChromaデータベースを作成しました。"
    )


def main():
    try:
        pages = load_company_pdfs(
            PDF_DIRECTORY
        )

        chunks = split_documents(
            pages
        )

        create_database(
            chunks
        )

        print(
            "\nデータベース作成完了です。"
        )

    except Exception as error:
        print(
            "\nエラーが発生しました。"
        )
        print(
            f"詳細: {error}"
        )


if __name__ == "__main__":
    main()