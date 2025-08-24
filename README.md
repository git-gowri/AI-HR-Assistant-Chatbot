# **README.md**

## **Project Overview**

Hiring Assistant Chatbot is a Streamlit-based candidate screening tool that collects candidate details step-by-step and generates tailored technical questions based on their declared tech stack using an Ollama language model.

## **Setup & Run Instructions**

1. Clone the repo and navigate into it. 
2. Create and activate a Python virtual environment. 
3. Install dependencies: pip install \-r requirements.txt 
4. Set environment variables for Ollama model and server URL (optional, defaults provided). 
5. Run the app with: streamlit run app.py 
6. Interact with the chatbot in the browser.

## **Design Details**

## **Architecture**

* Uses LangGraph StateGraph to manage conversation flow between two main nodes: data collection and question generation. 
* Employs LangChain Core for prompt and message formatting. 
* Streams responses asynchronously from Ollama's LLM. 
* Streamlit manages UI and session state for smooth user interaction.

## **Async Programming**

* Key operations such as LLM response streaming are performed asynchronously to maintain UI responsiveness. 
* Ollama chat streaming uses async functions to yield partial outputs in real-time. 
* The main chatbot logic runs within an asyncio event loop integrated into Streamlit’s workflow to handle async calls effectively.

## **Input Collection & Validation**

* Collects name, email, phone, experience, desired roles, location, and tech stack in sequence. 
* Simple built-in validators ensure email and phone roughly match expected formats.

## **Prompting Strategy**

* System and user prompts guide the assistant to gather info, confirm tech stack, and generate focused technical questions. 
* Question generation outputs 3–5 concise questions per technology with clear formatting.

## **Challenges Addressed**

* Handling input errors with immediate feedback. 
* Preserving state across Streamlit reruns. 
* Allowing users to confirm or update their tech stack before question generation. 
* Streaming LLM output dynamically to the UI with asynchronous updates.

This concise structure supports easy setup, clear interaction, and modular extensibility for the hiring assistant chatbot.

