import os
import shutil

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI


load_dotenv()


class PDFRagSystem:
    def __init__(self, persist_directory="./chroma_pdf_db"):
        self.persist_directory = persist_directory

        # 日本語を含む複数言語に対応したEmbeddingモデル
        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-base"
        )

        self.vectorstore = None

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.3
        )

    def load_pdf(self, pdf_path):
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"PDFファイルが見つかりません: {pdf_path}"
            )

        # PDFをページ単位で読み込む
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        if not pages:
            raise ValueError("PDFから文章を読み取れませんでした。")

        print(f"PDFを読み込みました: {len(pages)}ページ")

        # 長い文章を小さく分割
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", "。", "、", " ", ""]
        )

        splits = text_splitter.split_documents(pages)

        print(f"チャンク数: {len(splits)}")

        # 前回のデータベースを作り直す
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)

        # チャンクをベクトル化してChromaへ保存
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

        print("PDFの登録が完了しました。")

    def query(self, question, k=4):
        if self.vectorstore is None:
            raise ValueError(
                "先に load_pdf() を実行してください。"
            )

        # 質問に近いチャンクを検索
        retrieved_documents = self.vectorstore.similarity_search(
            question,
            k=k
        )

        context_parts = []

        for document in retrieved_documents:
            page_number = document.metadata.get("page")

            if page_number is not None:
                page_text = f"ページ: {page_number + 1}"
            else:
                page_text = "ページ: 不明"

            context_parts.append(
                f"{page_text}\n{document.page_content}"
            )

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""
以下のPDFの参考情報だけを使って、質問に日本語で答えてください。
参考情報に答えがない場合は、
「PDFの参考情報からは分かりません」と答えてください。

参考情報:
{context}

質問:
{question}

回答:
"""

        response = self.llm.invoke(prompt)

        sources = []

        for document in retrieved_documents:
            page_number = document.metadata.get("page")

            sources.append({
                "page": page_number + 1
                if page_number is not None
                else None,
                "content": document.page_content
            })

        return {
            "result": response.content,
            "source_documents": sources
        }


def main():
    rag = PDFRagSystem()

    pdf_path = r"C:\ランスタッド\PDF\電話応対のビジネスマナー.pdf"

    rag.load_pdf(pdf_path)

    result = rag.query("この文書の要点は何ですか？")

    print("\n回答:")
    print(result["result"])

    print("\n参照したページ:")
    for source in result["source_documents"]:
        print(f"- {source['page']}ページ")


if __name__ == "__main__":
    main()