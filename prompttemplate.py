import os
import shutil
from typing import Any, List, Tuple

from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.retrievers import EnsembleRetriever

try:
    # 新しいLangChain
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    # 古いLangChain
    from langchain.retrievers import EnsembleRetriever

class PDFRagSystem:
    def __init__(
        self,
        persist_directory="./chroma_prompt_db"
    ):
        self.persist_directory = persist_directory

        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-base"
        )

        self.cross_encoder = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        self.vectorstore = None
        self.bm25_retriever = None
        self.ensemble_retriever = None

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.3
        )

    def load_pdf(
        self,
        pdf_path: str,
        initial_k: int = 20
    ) -> None:

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"PDFファイルが見つかりません: {pdf_path}"
            )

        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        pages = [
            page
            for page in pages
            if page.page_content.strip()
        ]

        if not pages:
            raise ValueError(
                "PDFから文章を読み取れませんでした。"
            )

        print(f"PDFを読み込みました: {len(pages)}ページ")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        splits = text_splitter.split_documents(pages)

        if not splits:
            raise ValueError(
                "チャンクを作成できませんでした。"
            )

        print(f"チャンク数: {len(splits)}")

        search_k = min(initial_k, len(splits))

        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)

        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

        vector_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": search_k}
        )

        self.bm25_retriever = (
            BM25Retriever.from_documents(splits)
        )

        self.bm25_retriever.k = search_k

        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[
                vector_retriever,
                self.bm25_retriever
            ],
            weights=[0.5, 0.5]
        )

        print("ハイブリッド検索の準備が完了しました。")

    def rerank_documents(
        self,
        question: str,
        documents: List[Any],
        top_k: int = 4
    ) -> List[Tuple[Any, float]]:

        if not documents:
            return []

        pairs = [
            [question, document.page_content]
            for document in documents
        ]

        scores = self.cross_encoder.predict(pairs)

        document_score_pairs = [
            (document, float(score))
            for document, score in zip(
                documents,
                scores
            )
        ]

        document_score_pairs.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return document_score_pairs[:top_k]

    def query(
        self,
        question: str,
        final_k: int = 4
    ) -> dict:

        if self.ensemble_retriever is None:
            raise ValueError(
                "先にload_pdf()を実行してください。"
            )

        print(f"\n質問: {question}")
        print("初期検索を実行しています...")

        initial_documents = (
            self.ensemble_retriever.invoke(question)
        )

        print(
            f"初期検索結果: {len(initial_documents)}件"
        )

        if not initial_documents:
            return {
                "result": "関連する文章を見つけられませんでした。",
                "source_documents": []
            }

        print("Re-rankingを実行しています...")

        reranked_results = self.rerank_documents(
            question=question,
            documents=initial_documents,
            top_k=final_k
        )

        print("\nRe-ranking結果:")

        for rank, (document, score) in enumerate(
            reranked_results,
            start=1
        ):
            page_number = document.metadata.get("page")

            if page_number is not None:
                page_text = f"{page_number + 1}ページ"
            else:
                page_text = "ページ不明"

            print(
                f"{rank}位: {page_text} "
                f"/ スコア {score:.4f}"
            )

        context_parts = []

        for document, score in reranked_results:
            page_number = document.metadata.get("page")

            if page_number is not None:
                page_text = f"{page_number + 1}ページ"
            else:
                page_text = "ページ不明"

            context_parts.append(
                f"【出典: {page_text}】\n"
                f"{document.page_content}"
            )

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""
あなたは電話応対マニュアルの案内アシスタントです。

以下の参考情報だけを使って質問に答えてください。

【参考情報】
{context}

【質問】
{question}

【ルール】
・参考情報に書かれている内容だけを使う
・推測や一般知識は使わない
・参考情報にない内容は
「参考情報からは分かりません」と答える
・簡潔で分かりやすい日本語で説明する
・必要に応じて箇条書きを使う
・回答の根拠となるページ番号を示す
・実際に回答の根拠として使ったページだけを示す

【回答形式】
結論:
質問への回答を簡潔に書く

理由・補足:
必要な説明を書く

参考ページ:
根拠として使用したページ番号を書く

【回答】
"""

        print("\nChatGPTが回答を作成しています...")

        response = self.llm.invoke(prompt)

        sources = []

        for document, score in reranked_results:
            page_number = document.metadata.get("page")

            sources.append({
                "page": (
                    page_number + 1
                    if page_number is not None
                    else None
                ),
                "score": score,
                "content": document.page_content
            })

        return {
            "result": response.content,
            "source_documents": sources
        }


def main():
    rag = PDFRagSystem()

    pdf_path = (
        r"C:\ランスタッド\PDF"
        r"\電話応対のビジネスマナー.pdf"
    )

    rag.load_pdf(
        pdf_path=pdf_path,
        initial_k=20
    )

    question = (
        "電話を受けるときに"
        "大切なことは何ですか？"
    )

    result = rag.query(
        question=question,
        final_k=4
    )

    print("\n回答:")
    print(result["result"])

    print("\n参照した文書:")

    for source in result["source_documents"]:
        page = source["page"]
        score = source["score"]

        if page is not None:
            page_text = f"{page}ページ"
        else:
            page_text = "ページ不明"

        print(
            f"- {page_text} "
            f"/ スコア {score:.4f}"
        )


if __name__ == "__main__":
    main()