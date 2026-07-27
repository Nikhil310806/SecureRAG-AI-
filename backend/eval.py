import os
import asyncio
from datasets import Dataset
from ragas import evaluate
from langchain_mistralai.chat_models import ChatMistralAI
from ragas.metrics import Faithfulness, AnswerRelevancy
from langchain_groq import ChatGroq
from ragas.llms import LangchainLLMWrapper
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper

from app import generate_rag_answer

GROQ_API_KEY = os.getenv("GROQ_API_KEY") or "YOUR_ACTUAL_GROQ_API_KEY"
os.environ["GROQ_API_KEY"] = GROQ_API_KEY
raw_llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)
# MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
# raw_llm = ChatMistralAI(
#     model="mistral-large-latest",
#     api_key=MISTRAL_API_KEY
# )
llm = LangchainLLMWrapper(raw_llm)

raw_embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
embedding = LangchainEmbeddingsWrapper(raw_embedding)

# eval_questions = [
#     "What were the main factors behind FinSolve Technologies’s 25% revenue growth in 2024?",
#      "Which expense category had the highest increase in 2024, and what were its major components?",
#      "How did vendor-related expenses impact FinSolve Technologies’s profitability and cash flow?",
#      "What recommendations were given to improve cash flow management and reduce operational costs?",
#    "Which financial ratios performed better than the industry benchmark, and what do they indicate about the company?"
# ]

eval_questions = [
    "What were the main factors behind FinSolve Technologies’s 25% revenue growth in 2024?",
    "Which expense category had the highest increase in 2024, and what were its major components?",
    "How did vendor-related expenses impact FinSolve Technologies’s profitability and cash flow?",
    "What recommendations were given to improve cash flow management and reduce operational costs?",
    "Which financial ratios performed better than the industry benchmark, and what do they indicate about the company?",
    "What specific marketing strategies and regional targets drove the revenue expansion during Q2 2024?",
    "How did the company address the risk of vendor cost inflation and local supply challenges in Latin America during Q3?",
    "What was the trend in Gross Margin from Q1 to Q4 2024, and what primary factors drove this change?",
    "How did the financial metrics for Days Sales Outstanding (DSO) compare to the industry standard, and what action was recommended?",
    "What were the total annual cash inflows and allocations for investing activities across all quarters combined?"
    "What specific components made up the Vendor Services budget in Q1 2024, and what were their exact dollar allocations?",
    "How did the corporate strategy for marketing investments evolve between Q1 and Q4 2024 to manage rising seasonal operational costs?",
    "What were the explicit human resources and operational challenges highlighted as risks associated with FinSolve Technologies's global scalability?",
    "What specific percentage of the annual cash flow from operations was allocated to investing activities according to the Annual Summary data?",
    "How did Employee Benefits and HR Costs change from Q1 to Q4 2024, and what structural shifts caused this escalation?",
    "What specific discrepancy exists between the Annual Report overview and the Q4 quarterly entry regarding the primary factors influencing seasonal vendor charges?",
    "How did the financial metrics for Operating Expenses to Revenue Ratio and Net Margin compare against their respective industry benchmarks in the annual review?",
    "What explicit workflow automation solutions were recommended to optimize accounts payable processing and mitigate cash liquidity constraints?",
    "Which regional markets drove the 30% year-over-year revenue growth in Q3 2024, and what structural customer initiative was deployed there?",
    "What are the individual quarterly cash inflows generated from financing activities throughout the fiscal year 2024?"
  ]

eval_ground_truths = [
    "Revenue growth was mainly driven by the global expansion of services, especially in Asia and Europe.",
    "Vendor Services had a major increase, totaling $30M with an 18% rise. Major components were marketing-related expenses (40%), training and education (30%), software subscriptions (25%), and miscellaneous expenses (5%).",
    "Vendor-related expenses increased by 10%, which pressured profit margins. Delayed vendor payment cycles also impacted cash liquidity in the second half of 2024.",
    "Recommendations included automating vendor payments, negotiating better vendor pricing, consolidating suppliers, optimizing employee costs, and reducing non-core expenses like travel and office costs.",
    "Gross Margin (60% vs 55%), ROI (15% vs 12%), and Operating Expense to Revenue Ratio (40% vs 45%) performed better than industry benchmarks, indicating strong operational efficiency, effective use of capital, and good cost control.",
    "Revenue growth in Q2 2024 was fueled by strong performance in existing markets and early traction in Southeast Asia, supported by digital advertising and influencer partnerships.",
    "The company mitigated Latin American vendor inflation in Q3 by renegotiating contract terms with local suppliers to secure favorable pricing and reduce operational costs.",
    "Gross Margin expanded consistently throughout the year, rising from 58% in Q1, to 60% in Q2, 62% in Q3, and capping at 64% in Q4, driven by optimized pricing models and enhanced operational efficiencies.",
    "FinSolve's DSO was 45 days compared to the industry benchmark of 30 days. The report recommended accelerating global collections and further streamlining accounts receivable processes to correct this liquidity strain.",
    "Total annual cash flow allocations for investing activities reached $260 million, broken down quarter-by-quarter as Q1 ($50M), Q2 ($60M), Q3 ($70M), and Q4 ($80M), dedicated to R&D, market entries, and product enhancements."
    "In Q1 2024, Vendor Services totaled $120 million, with 40% ($48 million) allocated to marketing-related activities, including digital advertisements and corporate events.",
    "The corporate marketing strategy adjusted seasonal investments by transitioning from broad digital brand awareness campaigns in Q1 to performance-based influencer contracts in Q2, localized retention events in Q3, and fixed-cost promotions alongside targeted B2B campaigns in Q4.",
    "The explicit risks identified were operational scalability strains due to rapid organizational growth, legal and compliance challenges across varying international regulatory frameworks, and cash flow volatility stemming from high Days Sales Outstanding (DSO) and delayed vendor payment cycles.",
    "According to the 2024 Annual Summary, the company generated $1.5 billion from operations and invested $260 million into R&D and market expansions, which represents an allocation of approximately 17.33% of operational cash flow toward investing activities.",
    "Employee Benefits and HR Costs escalated sequentially from $45 million in Q1, to $47 million in Q2, $50 million in Q3, and $55 million in Q4, driven by core headcount expansion, specialized talent recruitment, regional training programs, and seasonal holiday hiring coupled with performance incentives.",
    "The Annual Report overview attributes vendor cost pressure directly to marketing-related events (dinner and corporate events), whereas the Q4 quarterly entry specifically attributes the late-year surge in vendor charges to high transaction volumes from holiday promotions and enterprise client acquisitions.",
    "FinSolve Technologies outperformed the industry benchmarks across both metrics: its Operating Expenses to Revenue Ratio was lower at 40% (vs. a 45% benchmark) indicating strict operational discipline, and its Net Margin remained strong and steady at 12% (vs. a 10% benchmark).",
    "The reports recommended implementing end-to-end automation within the accounts payable workflows to minimize human processing errors, accelerate vendor fulfillment times, clear overdue payments, and actively lower Days Sales Outstanding (DSO).",
    "The revenue growth in Q3 2024 was driven by strategic expansion into Latin American markets, supported by the implementation of localized merchant partnerships and customer loyalty programs.",
    "The cash inflows from financing activities across 2024 were $20 million in Q1, $25 million in Q2, $30 million in Q3, and $35 million in Q4, totaling $110 million for the full fiscal year."
  ]


# eval_ground_truths = [
#     "Revenue growth was mainly driven by the global expansion of services, especially in Asia and Europe.",
#      "Vendor Services had a major increase, totaling $30M with an 18% rise. Major components were marketing-related expenses (40%), training and education (30%), software subscriptions (25%), and miscellaneous expenses (5%).",
#      "Vendor-related expenses increased by 10%, which pressured profit margins. Delayed vendor payment cycles also impacted cash liquidity in the second half of 2024.",
#     "Recommendations included automating vendor payments, negotiating better vendor pricing, consolidating suppliers, optimizing employee costs, and reducing non-core expenses like travel and office costs.",
#      "Gross Margin (60% vs 55%), ROI (15% vs 12%), and Operating Expense to Revenue Ratio (40% vs 45%) performed better than industry benchmarks, indicating strong operational efficiency, effective use of capital, and good cost control."

# ]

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