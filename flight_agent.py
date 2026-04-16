import csv

class FlightAgent:
    def __init__(self, csv_path='flights.csv'):
        with open(csv_path, newline='', encoding='utf-8') as csvfile:
            self.flights = list(csv.DictReader(csvfile))

    def get_flights(self, destination, date):
        return [f for f in self.flights if f['destination'].lower() == destination.lower() and f['date'] == date]
