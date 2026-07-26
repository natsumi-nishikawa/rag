from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()


def load_company_pdfs(
    documents_directory: str
) -> list:
    """
    指定したフォルダ内にある
    すべてのPDFを読み込む。
    """

    folder_path = Path(documents_directory)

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

            all_pages.append(page)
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


def create_vectorstore(
    pages: list
) -> tuple:
    """
    PDFのページをチャンクに分割し、
    Chromaへ保存する。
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

    embeddings = HuggingFaceEmbeddings(
        model_name=(
            "sentence-transformers/"
            "paraphrase-multilingual-MiniLM-L12-v2"
        )
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    print(
        "\nChromaへ保存しました。"
    )

    return vectorstore, chunks


def search_documents(
    vectorstore: Chroma,
    question: str,
    search_count: int = 3
) -> list:
    """
    質問に関連するチャンクを検索し、
    重複した結果を除外する。
    """

    candidates = vectorstore.similarity_search(
        question,
        k=search_count * 2
    )

    unique_results = []
    seen = set()

    for document in candidates:
        file_name = document.metadata.get(
            "source_file",
            ""
        )

        page_number = document.metadata.get(
            "page"
        )

        content = document.page_content.strip()

        key = (
            file_name,
            page_number,
            content
        )

        if key in seen:
            continue

        seen.add(key)
        unique_results.append(document)

        if len(unique_results) >= search_count:
            break

    return unique_results


def create_context(
    results: list
) -> str:
    """
    検索結果をLLMに渡す文章へまとめる。
    """

    context_parts = []

    for document in results:
        file_name = document.metadata.get(
            "source_file",
            "ファイル名不明"
        )

        page_number = document.metadata.get(
            "page"
        )

        if page_number is not None:
            page_text = (
                f"{page_number + 1}ページ"
            )
        else:
            page_text = "ページ不明"

        context_part = (
            f"【ファイル】{file_name}\n"
            f"【ページ】{page_text}\n"
            f"【内容】\n"
            f"{document.page_content}"
        )

        context_parts.append(
            context_part
        )

    context = "\n\n---\n\n".join(
        context_parts
    )

    return context


def generate_answer(
    question: str,
    context: str
) -> str:
    """
    検索結果をもとにAI回答を生成する。
    """

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    prompt = f"""
あなたは社内ドキュメント検索AIです。

以下の参考資料だけを使って、
質問に日本語で回答してください。

【参考資料】
{context}

【質問】
{question}

【ルール】
・参考資料だけを利用してください
・参考資料に明確に書かれていない内容は断定しないでください
・資料の内容を分かりやすく言い換える場合は、
  資料から読み取れる範囲だけにしてください
・「Gensparkで作成」などの作成ツール情報は回答に含めないでください
・分からない場合は
「資料からは確認できません」
と回答してください
・最初に結論を簡潔に書いてください
・必要に応じて箇条書きを使ってください
・最後に参考ファイル名とページ番号を書いてください

【回答形式】
結論:
資料に書かれている範囲で簡潔に回答

補足:
必要な場合のみ記載

参考資料:
・ファイル名（ページ番号）
"""

    response = llm.invoke(
        prompt
    )

    return response.content


def display_search_results(
    results: list
) -> None:
    """
    検索された元の文章を表示する。
    """

    print(
        "\n========== 検索結果 =========="
    )

    for index, document in enumerate(
        results,
        start=1
    ):
        file_name = document.metadata.get(
            "source_file",
            "ファイル名不明"
        )

        page_number = document.metadata.get(
            "page"
        )

        if page_number is not None:
            page_text = (
                f"{page_number + 1}ページ"
            )
        else:
            page_text = "ページ不明"

        content = (
            document.page_content
            .replace("\n", " ")
            .strip()
        )

        print(
            f"\n--- 検索結果 {index} ---"
        )
        print(
            f"ファイル: {file_name}"
        )
        print(
            f"ページ: {page_text}"
        )
        print(
            f"内容: {content[:500]}"
        )


def main():
    try:
        documents_directory = (
            "sample_pdf"
        )

        pages = load_company_pdfs(
            documents_directory
        )

        vectorstore, chunks = (
            create_vectorstore(
                pages
            )
        )

        question = input(
            "\n質問を入力してください: "
        ).strip()

        if not question:
            print(
                "質問が入力されていません。"
            )
            return

        results = search_documents(
            vectorstore=vectorstore,
            question=question,
            search_count=3
        )

        if not results:
            print(
                "関連する資料が見つかりませんでした。"
            )
            return

        context = create_context(
            results
        )

        answer = generate_answer(
            question=question,
            context=context
        )

        print(
            "\n========== AI回答 =========="
        )
        print(
            answer
        )

        display_search_results(
            results
        )

    except FileNotFoundError as error:
        print(
            f"\nファイルエラー: {error}"
        )

    except NotADirectoryError as error:
        print(
            f"\nフォルダエラー: {error}"
        )

    except ValueError as error:
        print(
            f"\nデータエラー: {error}"
        )

    except Exception as error:
        print(
            "\n予期しないエラーが発生しました。"
        )
        print(
            f"詳細: {error}"
        )


if __name__ == "__main__":
    main()