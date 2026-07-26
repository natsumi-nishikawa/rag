import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI


load_dotenv()


class SimpleRAG:
    def __init__(self):
        # 無料でローカル実行するEmbeddingモデル
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vectorstore = None

        # OpenAIのチャットモデル
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

    def load_documents(self, texts):
        # 文字列をDocument形式に変換
        documents = [
            Document(page_content=text)
            for text in texts
        ]

        # 長い文章を小さく分割
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        splits = text_splitter.split_documents(documents)

        # 分割した文章をChromaへ保存
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings
        )

    def query(self, question, k=3):
        if self.vectorstore is None:
            raise ValueError(
                "先に load_documents() を実行してください。"
            )

        # 質問に近い文章を検索
        retrieved_documents = self.vectorstore.similarity_search(
            question,
            k=k
        )

        context = "\n\n".join(
            document.page_content
            for document in retrieved_documents
        )

        prompt = f"""
次の参考情報だけを使って、質問に日本語で答えてください。
参考情報に答えがない場合は、「参考情報からは分かりません」と答えてください。

参考情報:
{context}

質問:
{question}
"""

        response = self.llm.invoke(prompt)

        return {
            "result": response.content,
            "source_documents": retrieved_documents
        }


def main():
    rag = SimpleRAG()

    texts = [
        "RAGは、関連する情報を検索してからAIに回答させる仕組みです。",
        "Chromaは、文章をベクトルとして保存し、似た内容を検索できるデータベースです。",
        "Embeddingは、文章の意味を数値の集まりに変換する処理です。"
    ]

    rag.load_documents(texts)

    result = rag.query("Chromaとは何ですか？")

    print("回答:")
    print(result["result"])


if __name__ == "__main__":
    main()