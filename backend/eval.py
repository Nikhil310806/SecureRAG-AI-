import os
import asyncio
from datasets import Dataset
from ragas import evaluate

from ragas.metrics import Faithfulness, AnswerRelevancy
from langchain_groq import ChatGroq
from ragas.llms import LangchainLLMWrapper
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper

from app import generate_rag_answer

GROQ_API_KEY = os.getenv("GROQ_API_KEY") or "YOUR_ACTUAL_GROQ_API_KEY"
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

raw_llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)
llm = LangchainLLMWrapper(raw_llm)

raw_embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
embedding = LangchainEmbeddingsWrapper(raw_embedding)

eval_questions = [
    "What were the main factors behind FinSolve Technologies’s 25% revenue growth in 2024?",
     "Which expense category had the highest increase in 2024, and what were its major components?",
     "How did vendor-related expenses impact FinSolve Technologies’s profitability and cash flow?",
     "What recommendations were given to improve cash flow management and reduce operational costs?",
   "Which financial ratios performed better than the industry benchmark, and what do they indicate about the company?"
]

eval_ground_truths = [
    "Revenue growth was mainly driven by the global expansion of services, especially in Asia and Europe.",
     "Vendor Services had a major increase, totaling $30M with an 18% rise. Major components were marketing-related expenses (40%), training and education (30%), software subscriptions (25%), and miscellaneous expenses (5%).",
     "Vendor-related expenses increased by 10%, which pressured profit margins. Delayed vendor payment cycles also impacted cash liquidity in the second half of 2024.",
    "Recommendations included automating vendor payments, negotiating better vendor pricing, consolidating suppliers, optimizing employee costs, and reducing non-core expenses like travel and office costs.",
     "Gross Margin (60% vs 55%), ROI (15% vs 12%), and Operating Expense to Revenue Ratio (40% vs 45%) performed better than industry benchmarks, indicating strong operational efficiency, effective use of capital, and good cost control."

]

generated_answers = []
retrieved_contexts = []

print("[+] Executing live pipeline queries...")

for q in eval_questions:
    rag_output = generate_rag_answer(q)
    generated_answers.append(rag_output["answer"])
    
    chunks = [doc.page_content for doc in rag_output["docs"]]
    retrieved_contexts.append(chunks)

data = {
    "question": eval_questions,
    "ground_truth": eval_ground_truths,
    "answer": generated_answers,
    "contexts": retrieved_contexts
}

dataset = Dataset.from_dict(data)

print("[+] Customizing metric components to bypass API constraints...")
faithfulness_metric = Faithfulness(llm=llm)

relevancy_metric = AnswerRelevancy(llm=llm, embeddings=embedding, strictness=1)

print("[+] Evaluating production dataset with Ragas...")
result = evaluate(
    dataset,
    metrics=[faithfulness_metric, relevancy_metric]
)

print("\n--- Production Evaluation Results ---")
print(result)