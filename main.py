import os
# from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_text_splitters import CharacterTextSplitter
from langchain_classic.chains import RetrievalQA
# 本地embedding，无需调用接口
from langchain_community.embeddings import SentenceTransformerEmbeddings

api_key = "sk-jQQtiOoGumcHrS7tceYxETYTRnT0963xKzc6dlHmFiUnyDrF"
print("读取到的密钥：", api_key)

# 加载知识库
loader = TextLoader("knowledge_base.txt", encoding="utf-8")
documents = loader.load()

# 分割文本
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
texts = text_splitter.split_documents(documents)

# =========【修改点1】本地向量模型，不用OpenAIEmbeddings=========
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma.from_documents(texts, embeddings)

# 创建检索器
retriever = db.as_retriever(search_kwargs={"k": 1})

# =========【修改点2】增加base_url，更换模型名称=========
llm = ChatOpenAI(
    model_name="moonshot-v1-8k",
    openai_api_key=api_key,
    base_url="https://api.moonshot.cn/v1"
)
qa_chain = RetrievalQA.from_chain_type(llm, chain_type="stuff", retriever=retriever)

# 交互入口
if __name__ == "__main__":
    print("RAG问答启动！输入exit退出")
    while True:
        question = input("请输入问题：")
        if question.lower() == "exit":
            break
        result = qa_chain.invoke({"query": question})
        print("回答：", result["result"])