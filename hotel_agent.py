import csv

class HotelAgent:
    def __init__(self, csv_path='hotels.csv'):
        with open(csv_path, newline='', encoding='utf-8') as csvfile:
            self.hotels = list(csv.DictReader(csvfile))

    def get_hotels(self, location, date):
        return [h for h in self.hotels if h['location'].lower() == location.lower() and h['available_from'] <= date <= h['available_to']]
