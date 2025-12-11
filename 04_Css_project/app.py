import streamlit as st
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import os
import operator

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)

# Schema for structured output
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed Feedback For The Essay")
    score: int = Field(description="Score for the Essay out of 10", gt=0, le=10)

structured_model = llm.with_structured_output(EvaluationSchema)

# Define State
class CssState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    indivadual_scores: Annotated[list[int], operator.add]
    avg_score: float

# Evaluation functions
def evaluate_language(state: CssState):
    prompt = f"Evaluate the Language quality of the following essay and provide feedback and a score out of 10:\n\n{state['essay']}"
    output = structured_model.invoke(prompt)
    return {"language_feedback": output.feedback, "indivadual_scores": [output.score]}

def evaluate_analysis(state: CssState):
    prompt = f"Evaluate the depth of analysis of the following essay and provide feedback and a score out of 10:\n\n{state['essay']}"
    output = structured_model.invoke(prompt)
    return {"analysis_feedback": output.feedback, "indivadual_scores": [output.score]}

def evaluate_clarity(state: CssState):
    prompt = f"Evaluate the clarity of thought of the following essay and provide feedback and a score out of 10:\n\n{state['essay']}"
    output = structured_model.invoke(prompt)
    return {"clarity_feedback": output.feedback, "indivadual_scores": [output.score]}

def final_evaluation(state: CssState):
    prompt = (
        f"Based on the following feedbacks, create a summarized feedback:\n\n"
        f"Language feedback - {state['language_feedback']}\n\n"
        f"Depth of analysis feedback - {state['analysis_feedback']}\n\n"
        f"Clarity of thought feedback - {state['clarity_feedback']}"
    )
    overall_feedback = llm.invoke(prompt).content
    avg_score = sum(state["indivadual_scores"]) / len(state["indivadual_scores"])
    return {"overall_feedback": overall_feedback, "avg_score": avg_score}

# Build graph
graph = StateGraph(CssState)
graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_clarity", evaluate_clarity)
graph.add_node("final_evaluation", final_evaluation)

graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_clarity")

graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_clarity", "final_evaluation")
graph.add_edge("final_evaluation", END)

workflow = graph.compile()

# ---------------- Streamlit UI ---------------- #
st.set_page_config(page_title="Essay Evaluator", page_icon="📝", layout="wide")

st.title("📝 AI-Powered Essay Evaluator")
st.write("Paste your essay below and get detailed AI-powered feedback with scores.")

# Input text
essay_input = st.text_area("Enter your essay here:", height=300)

if st.button("Evaluate Essay"):
    if not essay_input.strip():
        st.warning("⚠️ Please paste an essay first.")
    else:
        with st.spinner("Evaluating essay... ⏳"):
            initial_state = {"essay": essay_input}
            result = workflow.invoke(initial_state)

        # Display results
        st.subheader("📊 Results")
        col1, col2 = st.columns(2)

        with col1:
            st.metric("Average Score", f"{result['avg_score']:.2f}/10")
            st.write("### Language Feedback")
            st.info(result["language_feedback"])

            st.write("### Depth of Analysis Feedback")
            st.info(result["analysis_feedback"])

        with col2:
            st.write("### Clarity of Thought Feedback")
            st.info(result["clarity_feedback"])

            st.write("### Overall Feedback")
            st.success(result["overall_feedback"])
