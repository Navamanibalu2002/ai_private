import os
from nlu_agent import NLUAgent
from flight_agent import FlightAgent
from accommodation_agent import AccommodationAgent
from recommendation_agent import RecommendationAgent

class Orchestrator:
    def __init__(self):
        self.nlu = NLUAgent()
        self.flight_agent = FlightAgent()
        self.accommodation_agent = AccommodationAgent()
        self.recommendation_agent = RecommendationAgent()
        self.state = {}

    def handle_user_input(self, user_input):
        # Step 1: NLU - extract intent and entities
        nlu_result = self.nlu.parse(user_input)
        intent = nlu_result.get('intent')
        entities = nlu_result.get('entities', {})
        self.state.update(entities)

        # Step 2: Check for missing info
        if intent == 'book_travel':
            if 'destination' not in self.state:
                return "Where do you want to travel?"
            if 'date' not in self.state:
                return "What date do you want to travel?"
            # Step 3: Query agents
            flights = self.flight_agent.find_flights(self.state['destination'], self.state['date'])
            hotels = self.accommodation_agent.find_hotels(self.state['destination'], self.state['date'])
            activities = self.recommendation_agent.recommend_activities(self.state['destination'], self.state['date'])
            # Step 4: Aggregate and respond
            response = self.format_response(flights, hotels, activities)
            self.state = {}  # Reset state after fulfilling
            return response
        else:
            return "Sorry, I can only help with travel planning."

    def format_response(self, flights, hotels, activities):
        response = "Here are your travel options:\n"
        response += "\nFlights:\n" + ("\n".join(flights) if flights else "No flights found.")
        response += "\n\nHotels:\n" + ("\n".join(hotels) if hotels else "No hotels found.")
        response += "\n\nActivities:\n" + ("\n".join(activities) if activities else "No activities found.")
        return response

if __name__ == "__main__":
    orchestrator = Orchestrator()
    print("Welcome to the Travel Assistant!")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        response = orchestrator.handle_user_input(user_input)
        print("Assistant:", response)
