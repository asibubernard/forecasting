"""
Ghana Macro Forecasting Dashboard — Flask App
"""
from flask import Flask, render_template, jsonify, request
import sqlite3, os, sys, json
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))
from forecast_model import run_forecasts

app = Flask(__name__)
DB  = os.path.join(os.path.dirname(__file__), 'data', 'forecast.db')

_cache = {}

def get_forecasts(horizon=5):
    key = str(horizon)
    if key not in _cache:
        _cache[key] = run_forecasts(horizon)
    return _cache[key]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/forecast')
def forecast():
    horizon = int(request.args.get('horizon', 5))
    results = get_forecasts(horizon)
    return jsonify(results)

@app.route('/api/refresh')
def refresh():
    _cache.clear()
    horizon = int(request.args.get('horizon', 5))
    results = get_forecasts(horizon)
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, port=5002)
