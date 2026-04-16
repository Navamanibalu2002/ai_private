
import os
import csv
from collections import deque
from dotenv import load_dotenv
# Import new agents
from flight_agent import FlightAgent
from hotel_agent import HotelAgent
from activity_agent import ActivityAgent

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_AI_STUDIO_API_KEY")
GOOGLE_MODEL = os.getenv("GOOGLE_AI_STUDIO_MODEL", "gemini-1.5-pro-latest")

# Helper to load CSV data
def load_csv(filename):
    with open(filename, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        return list(reader)

class RAGAgent:
    def __init__(self, max_history=5):
        self.history = deque(maxlen=max_history)
        self.flight_agent = FlightAgent()
        self.hotel_agent = HotelAgent()
        self.activity_agent = ActivityAgent()

    def add_to_history(self, role, content):
        self.history.append({"role": role, "content": content})

    def build_intent_prompt(self):
        history_str = "\n".join([f"{h['role'].capitalize()}: {h['content']}" for h in self.history])
        prompt = (
            "You are an AI assistant that extracts the user's intent and relevant entities (destination, date, preferences) from the conversation. "
            "Return a JSON object with keys: intent, destination, date, preferences. "
            "If any value is missing, set it to null.\n"
            f"Conversation history:\n{history_str}\n"
            "JSON:"
        )
        return prompt

    def extract_intent_entities(self):
        prompt = self.build_intent_prompt()
        # Placeholder for Google AI Studio API call
        # Replace with actual API call as per Google AI Studio SDK
        # Example: response = google_ai_studio.generate(prompt, api_key=GOOGLE_API_KEY, model=GOOGLE_MODEL)
        # For demonstration, use a mock response:
        import re, json
        # Very basic mock extraction for demo
        last_user = self.history[-1]["content"].lower() if self.history else ""
        intent = "book_travel" if ("travel" in last_user or "flight" in last_user) else None
        destination = None
        date = None
        preferences = []
        # Extract destination (look for 'to <city>')
        m = re.search(r'to ([a-zA-Z ]+)', last_user)
        if m:
            destination = m.group(1).strip().title()
        # Extract date (look for date-like pattern)
        m = re.search(r'(\d{4}-\d{2}-\d{2}|may \d+|june \d+|\d+ may|\d+ june)', last_user)
        if m:
            date = m.group(1).strip().title()
        # Extract preferences (beach, trekking, etc.)
        for pref in ["beach", "trekking", "spa", "fort", "backwater"]:
            if pref in last_user:
                preferences.append(pref)
        result = {
            "intent": intent,
            "destination": destination,
            "date": date,
            "preferences": preferences if preferences else None
        }
        return result

    def retrieve(self, intent_entities):
        destination = intent_entities.get("destination")
        date = intent_entities.get("date")
        preferences = intent_entities.get("preferences")
        flights = self.flight_agent.get_flights(destination, date) if destination and date else []
        hotels = self.hotel_agent.get_hotels(destination, date) if destination and date else []
        activities = self.activity_agent.get_activities(destination) if destination else []
        return flights, hotels, activities

    def build_response(self, intent_entities, flights, hotels, activities):
        destination = intent_entities.get("destination")
        date = intent_entities.get("date")
        response = ""
        # Step 1: Flights
        if destination and date:
            if flights:
                response += f"✈️ Available flights to {destination} on {date}:\n"
                for f in flights:
                    response += f"  • {f.get('airline')} Flight {f.get('flight_id')} from {f.get('origin')} at {f.get('departure_time')} (₹{f.get('price')})\n"
            else:
                response += f"❌ Sorry, no flights found to {destination} on {date}.\n"
            # Step 2: Ask for accommodation
            response += f"\n🏨 Do you need accommodation in {destination}? (yes/no)"
        elif destination and not date:
            response += f"📅 Please provide your travel date to {destination} to see available flights."
        else:
            response += "🌍 Please provide your travel destination and date."
        return response.strip()

    def call_google_model(self, prompt):
        # No longer used for user-facing output
        return prompt

    def chat(self, user_input):
        self.add_to_history("user", user_input)
        intent_entities = self.extract_intent_entities()
        flights, hotels, activities = self.retrieve(intent_entities)
        response = self.build_response(intent_entities, flights, hotels, activities)
        self.add_to_history("assistant", response)
        return response

if __name__ == "__main__":
    agent = RAGAgent()
    print("Welcome to the RAG-based Travel Assistant!")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        response = agent.chat(user_input)
        print("Assistant:", response)
