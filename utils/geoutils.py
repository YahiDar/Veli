import math
import json
import os

import pandas as pd
import psutil

from sklearn.cluster import DBSCAN
import rasterio
import geohash2
DIS_THRESHOLD = 1000 #meters
# DBSCAN_RADIUS = 20
DBSCAN_STD_FACTOR = 1.5
DBSCAN_SAMPLES = 12
R = 6371000.0 # Radius of earth in meters


# RANGES = {
#     'PM10':(-50,1000),
#     'PM2.5':(-50,1000),
#     'pm10':(-50,1000),
#     'Ox': (-70,500),
#     'ZWR': (0,400),
#     'PM10':(-50,1000),
#     'pres': (900,1300),
#     'no2': (0,750), 
#     'pm10_kal':(-50,1000),
#     'BC': (-5,40),
#     'pm25':(-50,1000),
#     'CO': (-500,20000),
#     'NOx':(-50, 2000),
#     'NO':(-20,2000),
#     'O3':(-30,800),
#     'H2S':(-10,40),
#     'SO2':(-30,1500),
#     'NH3':(-20,1000),
#     'NO2':(-200,1000),
#     'FN':(-10,100),
#     'BCWB':(-10,100),
#     'C10H8':(-5,50),
#     'C6H6':(-5,50),
#     'C7H8':(-5,50),
#     'C8H10':(-5,50),
#     'rh':(-2,105),
#     'pm25_kal':(-50,1000),
#     'temp':(-50,70),
#     'P0':(-50,1000),
#     'P1':(-50,1000),
#     'P2':(-50,1000),
#     'humidity':(-1,105),
#     'pressure':(90000,130000),
#     'temperature':(-50,70)

# }
list_of_variables = {    'PM10':'pm10',
    'PM10':'pm10',
    'P1':'pm10',
    'P2':'pm25',
    'PM2.5':'pm25', 
    'NO2':'no2',
    'NO':'no0',
    'humidity':'rh',
    'U':'rh',
    'temperature':'temp',
    'T':'temp',
}
RANGES = {
    'PM10':(-50,1000),
    'pm10':(-50,1000),
    'PM10':(-50,1000),
    'P1':(-50,1000),
    'pm10_kal':(-50,1000),
    'P2':(-50,1000),
    'PM2.5':(-50,1000),
    'pm25':(-50,1000),
    'pm25_kal':(-50,1000),
    'P0':(-50,1000),
    'no2': (0,750), 
    'NO2':(-200,1000),
    'NO':(-20,2000),
    'rh':(-2,105),
    'humidity':(-2,105),
    'U':(-2,105),
    'temp':(-50,70),
    'temperature':(-50,70),
    'T':(-50,70),
    'Ox': (-70,500),
    'ZWR': (0,400),
    'pres': (900,1300),
    'BC': (-5,40),
    'CO': (-500,20000),
    'NOx':(-50, 2000),
    'O3':(-30,800),
    'H2S':(-10,40),
    'SO2':(-30,1500),
    'NH3':(-20,1000),
    'FN':(-10,100),
    'BCWB':(-10,100),
    'C10H8':(-5,50),
    'C6H6':(-5,50),
    'C7H8':(-5,50),
    'C8H10':(-5,50),
    'pressure':(90000,130000),
    'P': (90000,130000),

}
'''
for sensor community:
P0 = PM1
P1 = PM10
P2 = PM2.5
'''

def haversine(lat1, lon1, lat2, lon2):
    # Convert latitude and longitude from degrees to radians
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    # Haversine formula
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    
    distance = R * c # Distance in meters
    return distance


def load_json_file(file_path):
    with open(file_path, 'r') as file:
        json_file = json.load(file)
    return json_file

def write_json_file(file_path, data):
    with open(file_path, 'w') as json_file:
        json.dump(data, json_file, indent=4)


def write_csv_file(file_path, data):
    data.to_csv(file_path, index=False)
