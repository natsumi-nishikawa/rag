import os
import shutil
from typing import List, Tuple, Any

from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.retrievers import EnsembleRetriever


load_dotenv()


class PDFRagSystem:
    def __init__(
        self,
        persist_directory="./chroma_hybrid_rerank_db"
    ):
        self.persist_directory = persist_directory

        # ベクトル検索用のEmbeddingモデル
        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-base"
        )

        # Re-ranking用のCrossEncoder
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
        """
        PDFを読み込み、ベクトル検索・BM25・
        ハイブリッド検索を準備する。
        """

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"PDFファイルが見つかりません: {pdf_path}"
            )

        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        # 文字が入っているページだけ残す
        pages = [
            page
            for page in pages
            if page.page_content.strip()
        ]

        if not pages:
            raise ValueError(
                "PDFから文章を読み取れませんでした。"
                "画像だけのPDFの場合はOCRが必要です。"
            )

        print(f"PDFを読み込みました: {len(pages)}ページ")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=[
                "\n\n",
                "\n",
                "。",
                "、",
                " ",
                ""
            ]
        )

        splits = text_splitter.split_documents(pages)

        if not splits:
            raise ValueError(
                "チャンクを作成できませんでした。"
            )

        print(f"チャンク数: {len(splits)}")

        # 文書数より大きいkを指定しない
        search_k = min(initial_k, len(splits))

        # 前回のChromaデータを削除
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)

        # ベクトル検索用データベース
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

        vector_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": search_k}
        )

        # BM25キーワード検索
        self.bm25_retriever = (
            BM25Retriever.from_documents(splits)
        )
        self.bm25_retriever.k = search_k

        # ベクトル検索とBM25を組み合わせる
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[
                vector_retriever,
                self.bm25_retriever
            ],
            weights=[0.5, 0.5]
        )

        print(
            "ハイブリッド検索の準備が完了しました。"
        )
        print(
            f"初期検索では最大{search_k}件を候補にします。"
        )

    def rerank_documents(
        self,
        question: str,
        documents: List[Any],
        top_k: int = 4
    ) -> List[Tuple[Any, float]]:
        """
        検索結果をCrossEncoderで再採点し、
        上位top_k件を返す。
        """

        if not documents:
            return []

        # 質問と各文書をペアにする
        pairs = [
            [question, document.page_content]
            for document in documents
        ]

        # CrossEncoderで関連度を採点
        scores = self.cross_encoder.predict(pairs)

        # 文書とスコアを組み合わせる
        document_score_pairs = [
            (document, float(score))
            for document, score in zip(
                documents,
                scores
            )
        ]

        # スコアが高い順に並べる
        document_score_pairs.sort(
            key=lambda item: item[1],
            reverse=True
        )

        # 上位top_k件だけ返す
        return document_score_pairs[:top_k]

    def query(
        self,
        question: str,
        final_k: int = 4
    ) -> dict:
        """
        ハイブリッド検索、Re-ranking、
        ChatGPTによる回答生成を行う。
        """

        if self.ensemble_retriever is None:
            raise ValueError(
                "先にload_pdf()を実行してください。"
            )

        print(f"\n質問: {question}")
        print("初期検索を実行しています...")

        # ベクトル検索＋BM25で候補を取得
        initial_documents = (
            self.ensemble_retriever.invoke(question)
        )

        print(
            f"初期検索結果: "
            f"{len(initial_documents)}件"
        )

        if not initial_documents:
            return {
                "result": (
                    "関連する文章を"
                    "見つけられませんでした。"
                ),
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
                page_text = (
                    f"{page_number + 1}ページ"
                )
            else:
                page_text = "ページ不明"

            print(
                f"{rank}位: {page_text} "
                f"/ スコア {score:.4f}"
            )

            # 検索された本文の先頭も表示
            preview = (
                document.page_content
                .replace("\n", " ")
                .strip()
            )

            print(f"  内容: {preview[:100]}")

        # 文書部分だけ取り出す
        retrieved_documents = [
            document
            for document, score in reranked_results
        ]

        context_parts = []

        for document, score in reranked_results:
            page_number = document.metadata.get("page")

            if page_number is not None:
                page_text = (
                    f"ページ: {page_number + 1}"
                )
            else:
                page_text = "ページ: 不明"

            context_parts.append(
                f"{page_text}\n"
                f"Re-rankingスコア: {score:.4f}\n"
                f"{document.page_content}"
            )

        context = "\n\n---\n\n".join(
            context_parts
        )

        prompt = f"""
以下のPDFの参考情報だけを使って、
質問に日本語で分かりやすく答えてください。

参考情報に答えがない場合は、
「PDFの参考情報からは分かりません」
と答えてください。

参考情報:
{context}

質問:
{question}

回答:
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


def main() -> None:
    rag = PDFRagSystem()

    pdf_path = (
        r"C:\ランスタッド\PDF"
        r"\電話応対のビジネスマナー.pdf"
    )

    # 最初の検索では最大20件を候補にする
    rag.load_pdf(
        pdf_path=pdf_path,
        initial_k=20
    )

    question = (
        "電話を受けるときに"
        "大切なことは何ですか？"
    )

    # Re-ranking後は上位4件を残す
    result = rag.query(
        question=question,
        final_k=4
    )

    print("\n回答:")
    print(result["result"])

    print("\n最終的に参照したページ:")

    if not result["source_documents"]:
        print("- 参照ページなし")
    else:
        for source in result["source_documents"]:
            print(
                f"- {source['page']}ページ "
                f"/ スコア {source['score']:.4f}"
            )


if __name__ == "__main__":
    main()