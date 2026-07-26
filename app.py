from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI


DATABASE_DIRECTORY = "chroma_db"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


load_dotenv()


@st.cache_resource
def load_vectorstore() -> Chroma:
    """
    保存済みのChromaデータベースを読み込む。
    """

    database_path = Path(
        DATABASE_DIRECTORY
    )

    if not database_path.exists():
        raise FileNotFoundError(
            "chroma_dbが見つかりません。"
            "先にcreate_db.pyを実行してください。"
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME
    )

    vectorstore = Chroma(
        persist_directory=DATABASE_DIRECTORY,
        embedding_function=embeddings
    )

    return vectorstore


@st.cache_resource
def load_llm() -> ChatOpenAI:
    """
    OpenAIのモデルを準備する。
    """

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    return llm


def search_documents(
    vectorstore: Chroma,
    question: str,
    search_count: int = 5
) -> list:
    """
    関連する文章を検索し、
    重複を除外する。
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

        seen.add(
            key
        )

        unique_results.append(
            document
        )

        if len(unique_results) >= search_count:
            break

    return unique_results


def create_context(
    results: list
) -> str:
    """
    検索結果をAIへ渡す文章にまとめる。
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

        context_part = f"""
【ファイル名】
{file_name}

【ページ】
{page_text}

【内容】
{document.page_content}
"""

        context_parts.append(
            context_part
        )

    return "\n\n---\n\n".join(
        context_parts
    )


def generate_answer(
    llm: ChatOpenAI,
    question: str,
    context: str,
    mode: str
) -> str:
    """
    選択されたモードに合わせて、
    回答の目的と形式を切り替える。
    """

    if mode == "社内ドキュメント検索":
        system_instruction = """
あなたは社内ドキュメント検索AIです。

社員が社内資料の内容を確認するための
検索アシスタントとして回答してください。

回答方針:
・質問に対する答えを直接示してください
・社内で確認しやすい簡潔な説明にしてください
・必要な情報だけを整理してください

回答形式:
結論:
質問への直接的な回答

詳細:
必要な補足説明

参考資料:
・ファイル名（ページ番号）
"""

    elif mode == "カスタマーサポートボット":
        system_instruction = """
あなたはお客様対応を行う
カスタマーサポートボットです。

回答方針:
・専門用語をできるだけ避けてください
・お客様に話しかける丁寧な言葉を使ってください
・最初にお困りごとへの共感を示してください
・操作や対応方法がある場合は番号付きで案内してください
・資料だけで解決できない場合は、
  担当者への問い合わせを案内してください
・社内向けの表現は使わないでください

回答形式:
ご案内:
お客様向けの丁寧な説明

対応手順:
1. 手順
2. 手順

解決しない場合:
担当者への問い合わせ案内

参考資料:
・ファイル名（ページ番号）
"""

    else:
        system_instruction = """
あなたは研究論文・技術資料を読み解く
研究論文アシスタントです。

回答方針:
・単なる質問回答ではなく、
  資料の内容を分析して整理してください
・質問に応じて、定義、目的、方法、
  結果、課題、限界を区別してください
・資料に記載がない項目は、
  「資料からは確認できません」
  と明記してください
・一般的な知識を勝手に追加しないでください

回答形式:
資料上の位置づけ:
この内容が資料内でどのように扱われているか

要点:
・重要点1
・重要点2

分析:
目的、方法、利用場面、課題などを整理

資料から確認できない点:
記載がなければ明記

参考資料:
・ファイル名（ページ番号）
"""

    prompt = f"""
{system_instruction}

【参考資料】
{context}

【質問】
{question}

【共通ルール】
・参考資料だけを利用してください
・参考資料に書かれていない内容は推測しないでください
・資料の内容を言い換える場合も、
  資料から読み取れる範囲だけにしてください
・Gensparkなどの資料作成ツール情報は
  回答に含めないでください
・参考資料に回答がない場合は
「資料からは確認できません」
  と回答してください
・最後に必ず参考ファイル名とページ番号を示してください
"""

    response = llm.invoke(
        prompt
    )

    return response.content


def display_sources(
    results: list
) -> None:
    """
    検索された元資料を画面に表示する。
    """

    with st.expander(
        "検索された参考資料を見る"
    ):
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

            st.markdown(
                f"### 検索結果 {index}"
            )

            st.write(
                f"ファイル: {file_name}"
            )

            st.write(
                f"ページ: {page_text}"
            )

            st.write(
                document.page_content
            )

            st.divider()


def main():
    st.set_page_config(
        page_title="ドキュメント活用AI",
        page_icon="📚",
        layout="centered"
    )

    mode = st.sidebar.selectbox(
        "モードを選択してください",
        [
            "社内ドキュメント検索",
            "カスタマーサポートボット",
            "研究論文アシスタント"
        ]
    )

    if mode == "社内ドキュメント検索":
        title = "📚 社内ドキュメント検索AI"
        description = (
            "社内PDF資料の内容について質問できます。"
        )
        placeholder = (
            "例：チャンクについて教えて"
        )

    elif mode == "カスタマーサポートボット":
        title = "💬 カスタマーサポートボット"
        description = (
            "お客様からの質問に、"
            "登録済み資料をもとに回答します。"
        )
        placeholder = (
            "例：電話でお客様を待たせる場合は？"
        )

    else:
        title = "🔬 研究論文アシスタント"
        description = (
            "研究資料や技術資料の内容を"
            "要約・整理して回答します。"
        )
        placeholder = (
            "例：この資料の目的を教えて"
        )

    st.title(
        title
    )

    st.write(
        description
    )

    try:
        vectorstore = load_vectorstore()
        llm = load_llm()

    except Exception as error:
        st.error(
            str(error)
        )
        st.stop()

    question = st.text_input(
        "質問を入力してください",
        placeholder=placeholder
    )

    search_button = st.button(
        "検索する",
        type="primary"
    )

    if search_button:
        if not question.strip():
            st.warning(
                "質問を入力してください。"
            )
            st.stop()

        with st.spinner(
            "資料を検索して回答を作成しています..."
        ):
            results = search_documents(
                vectorstore=vectorstore,
                question=question,
                search_count=5
            )

            if not results:
                st.warning(
                    "関連する資料が見つかりませんでした。"
                )
                st.stop()

            context = create_context(
                results
            )

            answer = generate_answer(
                llm=llm,
                question=question,
                context=context,
                mode=mode
            )

        st.subheader(
            "AI回答"
        )

        st.write(
            answer
        )

        display_sources(
            results
        )


if __name__ == "__main__":
    main()