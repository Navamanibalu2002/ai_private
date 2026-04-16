import csv

class ActivityAgent:
    def __init__(self, csv_path='activities.csv'):
        with open(csv_path, newline='', encoding='utf-8') as csvfile:
            self.activities = list(csv.DictReader(csvfile))

    def get_activities(self, location):
        return [a for a in self.activities if a['location'].lower() == location.lower()]
