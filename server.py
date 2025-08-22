from flask import Flask, jsonify, request, send_from_directory
from pathlib import Path
from game.Jamb import Jamb

app = Flask(__name__, static_folder='frontend')

# single Jamb instance for simplicity; in real app use sessions or per-user instances
game = Jamb()

# Serve frontend static files
@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('frontend', filename)

@app.route('/api/reset', methods=['POST'])
def api_reset():
    game.reset()
    return jsonify({"status": "ok"})

@app.route('/api/roll', methods=['POST'])
def api_roll():
    data = request.get_json() or {}
    keep = data.get('keep')
    values = game.roll(keep)
    return jsonify({"values": values, "roll_count": game.dice.roll_count})

@app.route('/api/allowed', methods=['GET'])
def api_allowed():
    return jsonify(game.allowed_scores())

@app.route('/api/preview', methods=['GET'])
def api_preview():
    # Return computed score for each category for each scorecard without storing
    preview = {}
    for name, sc in game.scorecards.items():
        preview[name] = {}
        for cat in sc.categories.keys():
            try:
                preview[name][cat] = sc.score(cat, game.dice)
            except Exception:
                preview[name][cat] = None
    return jsonify(preview)

@app.route('/api/select', methods=['POST'])
def api_select():
    # allow frontend to select a category for ChooseScorecard during roll_count == 1
    data = request.get_json() or {}
    category = data.get('category')
    if not category:
        return jsonify({"error": "category required"}), 400
    try:
        sc = game.scorecards.get('choose')
        if sc is None:
            return jsonify({"error": "choose scorecard not available"}), 400
        sc.select(category, game.dice)
        return jsonify({"status": "selected", "category": category})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/score', methods=['POST'])
def api_score():
    data = request.get_json()
    category = data.get('category')
    scorecard = data.get('scorecard')
    if not category or not scorecard:
        return jsonify({"error": "category and scorecard required"}), 400
    try:
        value = game.score(category, scorecard)
        return jsonify({"scored": value})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/state', methods=['GET'])
def api_state():
    # Return dice, roll_count, scorecard values and computed sums
    state = {
        "dice": game.dice.values,
        "roll_count": game.dice.roll_count,
        "scorecards": {},
        "chosen": {}
    }
    for name, sc in game.scorecards.items():
        # per-category stored values
        sc_vals = {k: (v.value if v.value is not None else None) for k, v in sc.categories.items()}
        # include sums computed by the scorecard
        sc_vals["sum1"] = sc.sum1
        sc_vals["sum2"] = sc.sum2
        sc_vals["sum3"] = sc.sum3
        state["scorecards"][name] = sc_vals
        # expose chosen (for ChooseScorecard highlighting) if present
        state["chosen"][name] = getattr(sc, "_chosen", None)
    return jsonify(state)

if __name__ == '__main__':
    app.run(debug=True)
