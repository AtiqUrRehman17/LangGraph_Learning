# import the dependen
from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict,Annotated
from dotenv import load_dotenv
from pydantic import BaseModel,Field
import os
import operator

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
# Initialize the model using the API key explicitly
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key = api_key)

# here lets make a shema for the output structured 
class EvaluationSchema(BaseModel):
    
    feedback:str = Field(description='Detailed Feedback For The Essay')
    score: int = Field(description='Score for the Essay out of 10',gt=0,le=10)
    
# lets pass the schema
structured_model = llm.with_structured_output(EvaluationSchema)

essay = '''
Artificial Intelligence in Pakistan

Artificial Intelligence (AI) is one of the most transformative technologies of the 21st century, reshaping industries, economies, and societies across the globe. In Pakistan, the interest in AI has grown rapidly in recent years as policymakers, academic institutions, and the private sector recognize its potential to address pressing challenges and unlock new opportunities. Although still in the early stages of adoption compared to developed nations, Pakistan is gradually positioning itself to benefit from the global AI revolution.

The Growing Importance of AI in Pakistan

Pakistan faces a range of challenges, from improving healthcare and education to managing urbanization and modernizing agriculture. AI offers innovative solutions in all these areas. For example, AI-powered diagnostic tools can support doctors in detecting diseases earlier, especially in rural areas where access to medical specialists is limited. In agriculture, AI can help farmers predict weather patterns, optimize crop yields, and reduce resource wastage. Similarly, in education, AI-based platforms can personalize learning experiences and expand access to quality content for students nationwide.

The government has also acknowledged AI’s importance. In 2018, the Ministry of Planning, Development and Reform launched the National Centre of Artificial Intelligence (NCAI) to promote research and development. More recently, Pakistan has started developing a National AI Policy to guide responsible innovation and ensure AI is used ethically and effectively. Such initiatives reflect a growing recognition that AI can play a key role in Pakistan’s long-term economic growth.

Opportunities for Economic Growth

AI is expected to be a major driver of the global digital economy, and Pakistan cannot afford to be left behind. With a large youth population and a thriving IT services sector, the country has significant potential to become a competitive player in the AI-driven global market. Pakistani freelancers already rank among the top contributors in the global gig economy, and training them in AI-related skills such as machine learning, data science, and natural language processing can open new avenues for high-value exports.

Startups and tech companies in Pakistan are also experimenting with AI applications, ranging from fintech solutions to e-commerce optimization. If properly supported through policy frameworks, venture capital, and collaboration with universities, these companies could generate both economic value and skilled employment opportunities.

Challenges to AI Adoption

Despite the promising outlook, Pakistan faces several challenges in adopting AI at scale. One of the most significant barriers is the lack of infrastructure—both in terms of high-speed internet and access to powerful computing resources. Additionally, there is a shortage of highly trained professionals who specialize in AI, data science, and advanced computing. While universities have begun offering AI-related degree programs, the gap between academic research and industry needs remains wide.

Another challenge is the ethical and regulatory framework for AI. Issues such as data privacy, algorithmic bias, and cybersecurity are critical in ensuring AI is used responsibly. Pakistan must develop clear policies that safeguard citizens’ rights while encouraging innovation. Without these safeguards, the risks of misuse could overshadow the potential benefits.

The Way Forward

To harness the full potential of AI, Pakistan must adopt a multi-pronged strategy. First, significant investment in education and skills development is essential to prepare the next generation of AI professionals. Second, public–private partnerships should be encouraged to accelerate AI research and deployment in key sectors like healthcare, agriculture, and governance. Third, the government must create an enabling environment for innovation by improving digital infrastructure and implementing clear, forward-looking AI regulations. Finally, raising awareness about AI among the general population can help reduce resistance to change and build trust in new technologies.

Conclusion

Artificial Intelligence represents both a challenge and an opportunity for Pakistan. While the country still has a long way to go in terms of infrastructure, skills, and regulation, the potential rewards are immense. If Pakistan can invest wisely in education, innovation, and governance, AI could become a powerful engine for economic development and social progress. In a world increasingly driven by technology, embracing AI is not a choice but a necessity for Pakistan’s future prosperity.
'''

prompt = f'Evaluate the Language quality of the following eassay and provide a feeback and also give a score out of 10 \n {essay}'
structured_model.invoke(prompt).feedback

# define a State
class CssState(TypedDict):
    
    essay:str
    language_feedback:str
    analysis_feedback:str
    clarity_feedback:str
    overall_feedback:str
    indivadual_scores:Annotated[list[int],operator.add]
    avg_score:float
    
# lets write a function for language
def evaluate_language(state: CssState):
    prompt = f"Evaluate the Language quality of the following eassay and provide a feeback and also give a score out of 10 \n {state['essay']}"
    
    output = structured_model.invoke(prompt)
    
    return {'language_feedback': output.feedback, 'indivadual_scores': [output.score]}

# lets write a function for analyis of depth
def evaluate_analysis(state: CssState):
    prompt = f"Evaluate the dep of analysis of the following eassay and provide a feeback and also give a score out of 10 \n {state['essay']}"
    
    output = structured_model.invoke(prompt)
    
    return {'analysis_feedback': output.feedback, 'indivadual_scores': [output.score]}

# lets write a function for analyis of depth
def evaluate_clarity(state: CssState):
    prompt = f"Evaluate the clarity of thought of the following eassay and provide a feeback and also give a score out of 10 \n {state['essay']}"
    
    output = structured_model.invoke(prompt)
    
    return {'clarity_feedback': output.feedback, 'indivadual_scores': [output.score]}

def final_evaluation(state: CssState):

    # summary feedback
    prompt = f'Based on the following feedbacks create a summarized feedback \n language feedback - {state["language_feedback"]} \n depth of analysis feedback - {state["analysis_feedback"]} \n clarity of thought feedback - {state["clarity_feedback"]}'
    overall_feedback = llm.invoke(prompt).content

    # avg calculate
    avg_score = sum(state['indivadual_scores'])/len(state['indivadual_scores'])

    return {'overall_feedback': overall_feedback, 'avg_score': avg_score}

# building graph
graph = StateGraph(CssState)
# add nodes
graph.add_node('evaluate_language',evaluate_language)
graph.add_node('evaluate_analysis',evaluate_analysis)
graph.add_node('evaluate_clarity',evaluate_clarity)
graph.add_node('final_evaluation',final_evaluation)

# add edges
graph.add_edge(START,'evaluate_language')
graph.add_edge(START,'evaluate_analysis')
graph.add_edge(START,'evaluate_clarity')

graph.add_edge('evaluate_language','final_evaluation')
graph.add_edge('evaluate_analysis','final_evaluation')
graph.add_edge('evaluate_clarity','final_evaluation')
graph.add_edge('final_evaluation',END)

# complie
workflow = graph.compile()

intial_state = {
    'essay':essay
}

reuslt = workflow.invoke(intial_state)
print(reuslt)