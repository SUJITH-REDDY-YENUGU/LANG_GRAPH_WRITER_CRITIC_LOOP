from typing import Annotated,List,Literal,Optional
from pydantic import BaseModel
from pyjokes import get_joke
from langgraph.graph import StateGraph,END
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()
#writing state with other data class
class Joke(BaseModel):
    text:str
    category:str

class JokeState(BaseModel):
    jokes:Annotated[List[Joke],"add"]=[]
    jokes_choice:Literal["n","c","q"]="n"
    category:str="neutral"
    language:str="en"
    quit:bool=False
    current_joke:str=""
    joke_score:int=0
    critic_reason:Optional[str]=None

lllm = ChatGroq(model="llama-3.1-8b-instant") 

#writing nodes 
def writer(state: JokeState) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a witty joke generator. Keep jokes short, clean, and funny."),
        ("human", f"Write a joke about {state.category} in {state.language}.")
    ])
    chain=prompt | lllm
    response=chain.invoke({})
    joke_text=response.content.strip()
    return {"current_joke":joke_text}

import re

def critic(state: JokeState) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict joke critic. Rate jokes 1-10 for humor, originality, and safety."),
        ("human", f"Rate this joke and explain briefly:\n\n{state.current_joke}")
    ])
    chain = prompt | lllm
    response = chain.invoke({})
    text = response.content.strip()

    # Look for a number between 1 and 10
    match = re.search(r"\b([1-9]|10)\b", text)
    if match:
        try:
            score = int(match.group(1))
        except ValueError:
            score = 5
    else:
        score = 5  # fallback if no number found

    return {"joke_score": score, "critic_reason": text}
def show_final_joke(state: JokeState) -> dict:
    print("\n--- Joke ---")
    print(state.current_joke)
    print(f"\nScore: {state.joke_score}/10")
    print(f"Critic: {state.critic_reason}")
    print("------------\n")

    new_joke = Joke(text=state.current_joke, category=state.category)
    return {
        "jokes": [new_joke],
        "current_joke": "",
        "joke_score": 0,
        "critic_reason": None,
    }


def show_menu(state: JokeState) -> dict:
    user_input = input("[n] Next  [c] Category  [q] Quit\n> ").strip().lower()
    return {"jokes_choice": user_input}

def update_category(state: JokeState) -> dict:
    categories = ["neutral", "chuck", "all"]
    try:
        selection = int(input("Select category [0=neutral, 1=chuck, 2=all]: ").strip())
        return {"category": categories[selection]}
    except (ValueError, IndexError):
        print("Invalid choice, keeping current category.")
        return {}

def exit_bot(state: JokeState) -> dict:
    print("Goodbye!")
    return {"quit": True}

def route_choice(state: JokeState) -> str:
    if state.jokes_choice == "n":
        return "writer"
    elif state.jokes_choice == "c":
        return "update_category"
    elif state.jokes_choice == "q":
        return "exit_bot"
    return "writer"

def build_joke_graph():
    workflow=StateGraph(JokeState)
    workflow.add_node("show_menu",show_menu)
    workflow.add_node("update_category", update_category)
    workflow.add_node("exit_bot", exit_bot)
    workflow.add_node("writer", writer)
    workflow.add_node("critic", critic)
    workflow.add_node("show_final_joke", show_final_joke)
    workflow.set_entry_point("show_menu")
    workflow.add_conditional_edges(
        "show_menu",
        route_choice,
        {
            "writer": "writer",
            "update_category": "update_category",
            "exit_bot": "exit_bot",
        },
    )
    workflow.add_edge("writer","critic")
    workflow.add_edge("critic","show_final_joke")
    workflow.add_edge("show_final_joke","show_menu")
    workflow.add_edge("update_category", "show_menu")
    workflow.add_edge("exit_bot", END)

    return workflow.compile()

def main():
    graph=build_joke_graph()
    graph.invoke(JokeState(),config={"recursion_limit":100})

if __name__=="__main__":
    main()