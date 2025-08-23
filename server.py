from flask import Flask, jsonify, request, send_from_directory
from pathlib import Path
from env import JambEnv
import time

# Helpers to flatten/unflatten actions consistent with JambEnv encoding
def _flatten_action(env: JambEnv, action_type: int, dice_keep_bits, scorecard_idx: int, category_idx: int) -> int:
    # dice_keep_bits: iterable of length 5 (0/1)
    dice_keep_index = 0
    for i, b in enumerate(dice_keep_bits):
        if b:
            dice_keep_index |= (1 << i)
    dice_keep_size = 2 ** 5
    base = dice_keep_size * env.num_scorecards * env.num_categories
    # Correct encoding (inverse of env._transform_action)
    action_int = (
        action_type * base
        + dice_keep_index * env.num_scorecards * env.num_categories
        + scorecard_idx * env.num_categories
        + category_idx
    )
    return action_int

def _unflatten_action(env: JambEnv, action_int: int):
    dice_keep_size = 2 ** 5
    base = dice_keep_size * env.num_scorecards * env.num_categories
    action_type = action_int // base
    rem = action_int % base
    dice_keep_index = rem // (env.num_scorecards * env.num_categories)
    rem = rem % (env.num_scorecards * env.num_categories)
    scorecard_idx = rem // env.num_categories
    category_idx = rem % env.num_categories
    dice_keep_bits = [(dice_keep_index >> i) & 1 for i in range(5)]
    return {
        "action_type": action_type,
        "dice_keep": dice_keep_bits,
        "scorecard_idx": scorecard_idx,
        "category_idx": category_idx,
    }

app = Flask(__name__, static_folder='frontend')

# Single environment instance (stateless per session for now)
env = JambEnv()
env_action_history = []  # list of dicts: {when, action, components, reward, info, obs_before, obs_after, dice_after, roll_count_after}

def _record_action(action_int: int, reward, info, obs_before=None):
    # capture observation after the step
    obs_after = _serialize_obs(env._get_obs())
    env_action_history.append({
        "when": int(time.time() * 1000),
        "action": action_int,
        "components": _unflatten_action(env, action_int),
        "reward": reward,
        "info": info,
        "obs_before": _serialize_obs(obs_before) if obs_before is not None else None,
        "obs_after": obs_after,
        "dice_after": env.game.dice.values[:],
        "roll_count_after": env.game.dice.roll_count,
    })

# Helper to ensure observation (with possible numpy arrays) is JSON serializable
def _serialize_obs(obs):
    if obs is None:
        return None
    out = {}
    for k, v in obs.items():
        if hasattr(v, 'tolist'):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out

# Serve frontend static files
@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('frontend', filename)

@app.route('/api/reset', methods=['POST'])
def api_reset():
    env.reset()
    env_action_history.clear()
    return jsonify({"status": "ok"})

@app.route('/api/roll', methods=['POST'])
def api_roll():
    data = request.get_json() or {}
    keep = data.get('keep') or [False]*5
    # Build action: type 0 (roll)
    dice_bits = [1 if k else 0 for k in keep]
    action_int = _flatten_action(env, 0, dice_bits, 0, 0)
    obs_before = _serialize_obs(env._get_obs())
    obs, reward, done, truncated, info = env.step(action_int)
    # Always record attempted action so dev-mode users can see invalid attempts
    _record_action(action_int, reward, info, obs_before=obs_before)
    if 'invalid_action' in info:
        return jsonify({"error": info['invalid_action']}), 400
    return jsonify({"values": env.game.dice.values, "roll_count": env.game.dice.roll_count})

@app.route('/api/allowed', methods=['GET'])
def api_allowed():
    return jsonify(env.game.allowed_scores())

@app.route('/api/preview', methods=['GET'])
def api_preview():
    # Return computed score for each category for each scorecard without storing
    preview = {}
    for name, sc in env.game.scorecards.items():
        preview[name] = {}
        for cat in sc.categories.keys():
            try:
                preview[name][cat] = sc.score(cat, env.game.dice)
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
        sc = env.game.scorecards.get('choose')
        if sc is None:
            return jsonify({"error": "choose scorecard not available"}), 400
        # Need category index for action flatten (scorecard index for 'choose')
        choose_idx = list(env.game.scorecards.keys()).index('choose')
        category_idx = list(sc.categories.keys()).index(category)
        action_int = _flatten_action(env, 1, [0]*5, choose_idx, category_idx)
        obs_before = _serialize_obs(env._get_obs())
        obs, reward, done, truncated, info = env.step(action_int)
        _record_action(action_int, reward, info, obs_before=obs_before)
        if 'invalid_action' in info:
            return jsonify({"error": info['invalid_action']}), 400
        return jsonify({"status": "selected", "category": category, "action": action_int})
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
        # map scorecard & category to indices
        if scorecard not in env.game.scorecards:
            return jsonify({"error": "invalid scorecard"}), 400
        scorecard_idx = list(env.game.scorecards.keys()).index(scorecard)
        cat_keys = list(env.game.scorecards[scorecard].categories.keys())
        if category not in cat_keys:
            return jsonify({"error": "invalid category"}), 400
        category_idx = cat_keys.index(category)
        # build action type 2
        action_int = _flatten_action(env, 2, [0]*5, scorecard_idx, category_idx)
        obs_before = _serialize_obs(env._get_obs())
        obs, reward, done, truncated, info = env.step(action_int)
        # Always record attempt so dev users can inspect invalid attempts
        _record_action(action_int, reward, info, obs_before=obs_before)
        if 'invalid_action' in info:
            return jsonify({"error": info['invalid_action']}), 400
        return jsonify({"scored": reward, "action": action_int})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/state', methods=['GET'])
def api_state():
    # Return dice, roll_count, scorecard values and computed sums
    state = {
        "dice": env.game.dice.values,
        "roll_count": env.game.dice.roll_count,
        "scorecards": {},
        "chosen": {},
        "observation": _serialize_obs(env._get_obs()),
        "action_history": env_action_history[-50:],  # last 50 actions
    }
    for name, sc in env.game.scorecards.items():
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
