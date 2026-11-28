import requests
import json
from pathlib import Path

# Data is gotten from
# Mars Science Laboratory – Curiosity (REMS) – live feed: 
# https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json
# data provided by Centro de Astrobiologia

def get_data():
    response = requests.get(
        "https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json"
    )

    data = response.json()

    #has testing file so other file doesn't get overwritten
    data_path = Path(__file__).resolve().parent / "xxxMarsWeatherData.json"
    with open(data_path, 'w', encoding='utf-8') as json_file:
        json.dump(data, json_file, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    get_data()