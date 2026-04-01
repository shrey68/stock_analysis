from crewai import Agent, Crew, Process, Task
import yaml
import os

def load_yaml(filepath):
    with open(filepath, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)

def run_crew_analysis(symbol, predicted_price, current_price, mse, rmse, sentiment_score, ml_decision):
    """
    Sets up and runs the CrewAI agents with context from the ML pipeline.
    Returns the final recommendation report.
    """
    
    # Setup LLM string for CrewAI to use via LiteLLM API
    llm_model = "ollama/mistral"
    
    # Load configs
    base_dir = os.path.dirname(os.path.abspath(__file__))
    agents_config_path = os.path.join(base_dir, 'config', 'agents.yaml')
    tasks_config_path = os.path.join(base_dir, 'config', 'tasks.yaml')
    
    agents_config = load_yaml(agents_config_path)
    tasks_config = load_yaml(tasks_config_path)
    
    def format_agent_field(text):
        return text.format(
            symbol=symbol, 
            sentiment_score=sentiment_score, 
            ml_decision=ml_decision
        )

    # Agents
    financial_analyst = Agent(
        role=format_agent_field(agents_config['financial_analyst']['role']),
        goal=format_agent_field(agents_config['financial_analyst']['goal']),
        backstory=format_agent_field(agents_config['financial_analyst']['backstory']),
        allow_delegation=False,
        llm=llm_model,
        verbose=True
    )

    research_analyst = Agent(
        role=format_agent_field(agents_config['research_analyst']['role']),
        goal=format_agent_field(agents_config['research_analyst']['goal']),
        backstory=format_agent_field(agents_config['research_analyst']['backstory']),
        allow_delegation=False,
        llm=llm_model,
        verbose=True
    )

    investment_advisor = Agent(
        role=format_agent_field(agents_config['investment_advisor']['role']),
        goal=format_agent_field(agents_config['investment_advisor']['goal']),
        backstory=format_agent_field(agents_config['investment_advisor']['backstory']),
        allow_delegation=False,
        llm=llm_model,
        verbose=True
    )
    
    # Tasks
    task1 = Task(
        description=tasks_config['financial_analysis_task']['description'].format(
            symbol=symbol, predicted_price=predicted_price, current_price=current_price, mse=mse, rmse=rmse
        ),
        expected_output=tasks_config['financial_analysis_task']['expected_output'],
        agent=financial_analyst
    )

    task2 = Task(
        description=tasks_config['market_research_task']['description'].format(
            symbol=symbol, sentiment_score=sentiment_score
        ),
        expected_output=tasks_config['market_research_task']['expected_output'],
        agent=research_analyst
    )

    task3 = Task(
        description=tasks_config['recommendation_task']['description'].format(
            symbol=symbol, ml_decision=ml_decision
        ),
        expected_output=tasks_config['recommendation_task']['expected_output'],
        agent=investment_advisor
    )
    
    # Crew
    crew = Crew(
        agents=[financial_analyst, research_analyst, investment_advisor],
        tasks=[task1, task2, task3],
        verbose=True,
        process=Process.sequential
    )
    
    result = crew.kickoff()
    return result
