from flask import Flask, jsonify, request, send_from_directory
from pathlib import Path
from env import JambEnv
import time
import os, glob
import pickle
import numpy as np
import numbers
from typing import Any, cast
from game.categories import categories as CATEGORY_NAMES

# Helpers to flatten/unflatten actions consistent with JambEnv encoding
def _flatten_action(env: JambEnv, action_type: int, dice_keep_bits, scorecard_idx: int, category_idx: int) -> int:
    # dice_keep_bits: iterable of length 5 (0/1)
    dice_keep_index = 0
    for i, b in enumerate(dice_keep_bits):
        if b:
            dice_keep_index |= (1 << i)
    dice_keep_size = 2 ** 5
    base = dice_keep_size * env.num_scorecards * env.num_categories
    # integer id encoding
    action_int = (
        action_type * base
        + dice_keep_index * env.num_scorecards * env.num_categories
        + scorecard_idx * env.num_categories
        + category_idx
    )
    return action_int

# Build the MultiDiscrete action array expected by the env
def _build_action_array(env: JambEnv, action_type: int, dice_keep_bits, scorecard_idx: int, category_idx: int):
    dice_keep_index = 0
    for i, b in enumerate(dice_keep_bits):
        if b:
            dice_keep_index |= (1 << i)
    scorecat_index = scorecard_idx * env.num_categories + category_idx
    return [int(action_type), int(dice_keep_index), int(scorecat_index)]

def _unflatten_action(env: JambEnv, action):
    # action may be an integer id OR a list/tuple representing the MultiDiscrete action
    dice_keep_bits = None
    if isinstance(action, int):
        dice_keep_size = 2 ** 5
        base = dice_keep_size * env.num_scorecards * env.num_categories
        action_type = action // base
        rem = action % base
        dice_keep_index = rem // (env.num_scorecards * env.num_categories)
        rem = rem % (env.num_scorecards * env.num_categories)
        scorecard_idx = rem // env.num_categories
        category_idx = rem % env.num_categories
        dice_keep_bits = [(dice_keep_index >> i) & 1 for i in range(5)]
    else:
        # assume list-like [action_type, dice_keep_index, scorecat_index]
        action_type = int(action[0])
        dice_keep_index = int(action[1])
        scorecat_index = int(action[2])
        dice_keep_bits = [(dice_keep_index >> i) & 1 for i in range(5)]
        scorecard_idx = scorecat_index // env.num_categories
        category_idx = scorecat_index % env.num_categories
    return {
        "action_type": int(action_type),
        "dice_keep": dice_keep_bits,
        "scorecard_idx": int(scorecard_idx),
        "category_idx": int(category_idx),
    }

app = Flask(__name__, static_folder='frontend')

# Single environment instance (stateless per session for now)
env = JambEnv()
env_action_history = []  # list of dicts: {when, action, components, reward, info, obs_before, obs_after, dice_after, roll_count_after}

# Models management: list and select .zip models from models/ directory
MODELS_DIR = Path("models")
selected_model = None  # store selected model filename (basename)

# Lazy-loaded model cache
loaded_model = None
loaded_model_path = None
loaded_model_algo = None

# Helpers for model listing and loading
def list_models():
    """Return list of available model filenames in MODELS_DIR."""
    try:
        if not MODELS_DIR.exists():
            return []
        files = [p.name for p in MODELS_DIR.iterdir() if p.is_file() and p.suffix.lower() in ('.zip', '.pkl', '.pt', '.model')]
        return sorted(files)
    except Exception:
        return []


def _try_load_model(name):
    """Try to load a model by filename from MODELS_DIR. Returns (model, algo_name) or (None, None) on failure.
    This version tries the exact algorithms you train with: PPO, A2C (stable_baselines3) and MaskablePPO (sb3_contrib),
    then falls back to joblib, dill, torch, and pickle.
    """
    path = MODELS_DIR / name
    if not path.exists():
        return None, None

    # 1) try stable-baselines3 PPO and A2C if available
    try:
        import importlib
        sb3 = importlib.import_module('stable_baselines3')
        for algo_name in ('PPO', 'A2C'):
            try:
                Algo = getattr(sb3, algo_name)
                m = Algo.load(str(path))
                return m, algo_name.lower()
            except Exception:
                continue
    except Exception:
        # stable_baselines3 not available or import failed
        pass

    # 2) try sb3_contrib MaskablePPO if available
    try:
        import importlib
        contrib = importlib.import_module('sb3_contrib')
        if hasattr(contrib, 'MaskablePPO'):
            try:
                Maskable = getattr(contrib, 'MaskablePPO')
                m = Maskable.load(str(path))
                return m, 'maskableppo'
            except Exception:
                pass
    except Exception:
        pass

    # 3) try joblib (common for scikit-learn / sklearn pipelines / some saved artifacts)
    try:
        import joblib
        m = joblib.load(str(path))
        return m, 'joblib'
    except Exception:
        pass

    # 4) try dill (more robust than pickle for complex objects)
    try:
        import dill
        with open(path, 'rb') as f:
            m = dill.load(f)
        return m, 'dill'
    except Exception:
        pass

    # 5) try torch (for torch.save / .pt / .pth files)
    try:
        import torch
        # load to cpu by default
        m = torch.load(str(path), map_location='cpu')
        return m, 'torch'
    except Exception:
        pass

    # 6) fallback to pickle
    try:
        with open(path, 'rb') as f:
            m = pickle.load(f)
        return m, 'pickle'
    except Exception as e:
        print("_try_load_model failed:", e)
        return None, None


# Optional imports for model loading/prediction
import pickle
import numpy as np
try:
    from stable_baselines3.common.base_class import BaseAlgorithm
except Exception:
    BaseAlgorithm = None


def _ensure_model_loaded():
    """Ensure the currently selected model is loaded into memory.
    Returns (model, None) on success or (None, error_message) on failure.
    This tries multiple loaders and surfaces a helpful error message when nothing works.
    """
    global loaded_model, loaded_model_path, selected_model, loaded_model_algo
    if not selected_model:
        return None, "no model selected"
    model_path = MODELS_DIR / selected_model
    if not model_path.exists():
        loaded_model = None
        loaded_model_path = None
        loaded_model_algo = None
        return None, f"model file not found: {model_path}"
    # If already loaded and same file, return it
    if loaded_model is not None and loaded_model_path == model_path:
        return loaded_model, None

    # Try the _try_load_model helper which implements multiple fallbacks
    m, algo = _try_load_model(selected_model)
    if m is None:
        loaded_model = None
        loaded_model_path = None
        loaded_model_algo = None
        return None, f"failed to load model '{selected_model}' using available loaders"

    loaded_model = m
    loaded_model_path = model_path
    loaded_model_algo = algo
    return loaded_model, None


def _prepare_obs_for_model(obs):
    """Convert the environment observation into a format the model.predict API will accept.
    This tries to convert list-like / numpy-like entries into numpy arrays while preserving dict structure.
    """
    if obs is None:
        return None
    if isinstance(obs, dict):
        out = {}
        for k, v in obs.items():
            if hasattr(v, 'tolist'):
                try:
                    out[k] = np.asarray(v)
                except Exception:
                    out[k] = v
            elif isinstance(v, (list, tuple)):
                try:
                    out[k] = np.asarray(v)
                except Exception:
                    out[k] = v
            else:
                out[k] = v
        return out
    if isinstance(obs, (list, tuple)):
        try:
            return np.asarray(obs)
        except Exception:
            return obs
    if hasattr(obs, 'tolist'):
        try:
            return np.asarray(obs)
        except Exception:
            return obs
    return obs


# helper to robustly coerce various numeric-like objects to Python int
def _to_int(x: Any) -> int:
    # Fast-path for native ints
    if isinstance(x, int) and not isinstance(x, bool):
        return x
    # Numbers (including numpy scalars)
    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, numbers.Number):
        try:
            return int(cast(Any, x))
        except Exception:
            pass
    # Try numpy conversions
    try:
        arr = np.asarray(x)
        if arr.size == 1:
            return int(arr.item())
    except Exception:
        pass
    # Try .tolist()
    try:
        tl = getattr(x, 'tolist', None)
        if callable(tl):
            val = tl()
            try:
                return int(cast(Any, val))
            except Exception:
                pass
    except Exception:
        pass
    # Last resort: coerce via str then int (may raise)
    try:
        return int(str(x))
    except Exception as e:
        raise ValueError(f"cannot convert to int: {e}")


def _predict_current_obs():
    """Make a prediction for the current environment observation using the selected model.
    Returns a serializable dict containing the raw model action output (no decoding/flattening)
    and, when possible, a decoded breakdown produced by _decode_action.
    """
    model, err = _ensure_model_loaded()
    if model is None:
        return {"error": err or "no model"}

    try:
        obs = env._get_obs()
        prepared = _prepare_obs_for_model(obs)

        # Determine whether the loaded model likely expects an action mask (MaskablePPO)
        use_mask = False
        try:
            if loaded_model_algo is not None and 'maskable' in str(loaded_model_algo).lower():
                use_mask = True
            else:
                try:
                    clsname = model.__class__.__name__
                    if 'mask' in clsname.lower():
                        use_mask = True
                except Exception:
                    pass
        except Exception:
            use_mask = False

        mask_to_pass = None
        if use_mask:
            # Try common attribute names on the env, fall back to no mask
            try:
                m = None
                for name in ('action_masks', 'actions_masks', 'action_mask', 'actions_mask'):
                    if hasattr(env, name):
                        attr = getattr(env, name)
                        try:
                            m = attr() if callable(attr) else attr
                        except Exception:
                            m = attr
                        break

                if m is not None:
                    # Normalize mask into a flat 1D numpy array when possible
                    if isinstance(m, (list, tuple)):
                        parts = [np.asarray(x).reshape(-1) for x in m]
                        mask_to_pass = np.concatenate(parts) if parts else None
                    elif isinstance(m, dict):
                        try:
                            keys = sorted(m.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
                        except Exception:
                            keys = list(m.keys())
                        parts = []
                        for k in keys:
                            try:
                                parts.append(np.asarray(m[k]).reshape(-1))
                            except Exception:
                                pass
                        mask_to_pass = np.concatenate(parts) if parts else np.asarray(m).reshape(-1)
                    else:
                        mask_to_pass = np.asarray(m).reshape(-1)

                    # Ensure 1D
                    try:
                        if mask_to_pass is not None and hasattr(mask_to_pass, 'ndim') and mask_to_pass.ndim > 1:
                            mask_to_pass = mask_to_pass.flatten()
                    except Exception:
                        pass
            except Exception:
                mask_to_pass = None

        # Call model.predict, passing mask only when available and supported
        raw_action = None
        try:
            if hasattr(model, 'predict'):
                if mask_to_pass is not None:
                    try:
                        raw_action, _ = model.predict(prepared, deterministic=True, action_masks=mask_to_pass)
                    except TypeError:
                        print("model.predict does not accept action_masks argument, calling without it")
                        # model.predict doesn't accept action_masks kwarg
                        raw_action, _ = model.predict(prepared, deterministic=True)
                else:
                    raw_action, _ = model.predict(prepared, deterministic=True)
            else:
                return {"error": "loaded model has no predict method"}
        except Exception as e:
            return {"error": f"model predict failed: {e}"}

        # Keep a raw copy for decoding attempts before converting to JSONable form
        raw_for_decode = raw_action

        # Convert numpy types into Python builtins for JSON serialization
        def _to_jsonable(x):
            try:
                if isinstance(x, np.generic):
                    return x.item()
                if isinstance(x, np.ndarray):
                    return x.tolist()
                if isinstance(x, (list, tuple)):
                    return [_to_jsonable(v) for v in x]
                # basic python primitives and dicts/lists are left as-is
                return x
            except Exception:
                # Fallback to string representation if conversion fails
                try:
                    return str(x)
                except Exception:
                    return None

        serializable_action = _to_jsonable(raw_action)

        # Attempt to coerce the raw model action into an int or 3-element list for decoding
        decoded = None
        try:
            candidate = None
            # Numpy scalar -> int
            if isinstance(raw_for_decode, np.generic):
                candidate = int(raw_for_decode.item())
            elif isinstance(raw_for_decode, np.ndarray):
                if raw_for_decode.size == 1:
                    candidate = int(raw_for_decode.item())
                else:
                    # flatten and convert to python list
                    candidate = raw_for_decode.reshape(-1).tolist()
            elif isinstance(raw_for_decode, (list, tuple)):
                # unwrap single-nested list if present
                if len(raw_for_decode) == 1 and isinstance(raw_for_decode[0], (list, tuple, np.ndarray)):
                    candidate = list(raw_for_decode[0])
                else:
                    candidate = list(raw_for_decode)
            elif isinstance(raw_for_decode, (int,)):
                candidate = int(raw_for_decode)
            else:
                # try to coerce to int from other numeric-like types
                try:
                    candidate = _to_int(raw_for_decode)
                except Exception:
                    candidate = None

            # If candidate is a list/tuple of numeric-like, try to convert elements to ints
            if isinstance(candidate, (list, tuple)):
                try:
                    candidate = [int(_to_int(x)) for x in candidate]
                except Exception:
                    # leave as-is; decoding will fail if unsuitable
                    pass

            # Now attempt decoding via _decode_action
            if candidate is not None:
                try:
                    decoded = _decode_action(env, candidate)
                except Exception:
                    decoded = None
        except Exception:
            decoded = None

        return {"action": serializable_action, "decoded": decoded}

    except Exception as e:
        return {"error": f"prediction error: {e}"}
def _record_action(action_rep, reward, info, obs_before=None):
    # Normalize to an action array [action_type, dice_keep_index, scorecat_index]
    if isinstance(action_rep, int):
        # convert integer id into components then array
        comp = _unflatten_action(env, action_rep)
        dice_bits = comp["dice_keep"]
        dice_keep_index = 0
        for i, b in enumerate(dice_bits):
            if b:
                dice_keep_index |= (1 << i)
        scorecat_index = comp["scorecard_idx"] * env.num_categories + comp["category_idx"]
        action_array = [int(comp["action_type"]), int(dice_keep_index), int(scorecat_index)]
    else:
        action_array = [int(action_rep[0]), int(action_rep[1]), int(action_rep[2])]

    # capture observation after the step
    obs_after = _serialize_obs(env._get_obs())
    env_action_history.append({
        "when": int(time.time() * 1000),
        # store the action as the array form so front-end sees the MultiDiscrete values directly
        "action": action_array,
        "components": _unflatten_action(env, action_array),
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
    # If it's a dict, recurse per-key
    if isinstance(obs, dict):
        out = {}
        for k, v in obs.items():
            if hasattr(v, 'tolist'):
                try:
                    out[k] = v.tolist()
                except Exception:
                    out[k] = list(v)
            elif isinstance(v, (list, tuple)):
                out[k] = [_serialize_obs(x) for x in v]
            else:
                out[k] = v
        return out
    # If it's a list/tuple, recurse
    if isinstance(obs, (list, tuple)):
        return [_serialize_obs(x) for x in obs]
    # If it's a numpy array or similar with tolist
    if hasattr(obs, 'tolist'):
        try:
            return obs.tolist()
        except Exception:
            try:
                return list(obs)
            except Exception:
                return obs
    # Fallback: return as-is (JSONify will raise if not serializable)
    return obs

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
    # build both representations
    scorecard_idx = 0
    category_idx = 0
    action_array = _build_action_array(env, 0, dice_bits, scorecard_idx, category_idx)
    action_int = _flatten_action(env, 0, dice_bits, scorecard_idx, category_idx)
    obs_before = _serialize_obs(env._get_obs())
    obs, reward, done, truncated, info = env.step(action_array)
    # Always record attempted action so dev-mode users can see invalid attempts
    _record_action(action_array, reward, info, obs_before=obs_before)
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
        action_array = _build_action_array(env, 1, [0]*5, choose_idx, category_idx)
        obs_before = _serialize_obs(env._get_obs())
        obs, reward, done, truncated, info = env.step(action_array)
        _record_action(action_array, reward, info, obs_before=obs_before)
        if 'invalid_action' in info:
            return jsonify({"error": info['invalid_action']}), 400
        return jsonify({"status": "selected", "category": category, "action": action_array})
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
        action_array = _build_action_array(env, 2, [0]*5, scorecard_idx, category_idx)
        obs_before = _serialize_obs(env._get_obs())
        obs, reward, done, truncated, info = env.step(action_array)
        # Always record attempt so dev users can inspect invalid attempts
        _record_action(action_array, reward, info, obs_before=obs_before)
        if 'invalid_action' in info:
            return jsonify({"error": info['invalid_action']}), 400
        return jsonify({"scored": reward, "action": action_array})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/state', methods=['GET'])
def api_state():
    # Return dice, roll_count, scorecard values and computed sums
    # Try to fetch action masks from the environment (support multiple possible names)
    masks = None
    for name in ('action_masks', 'actions_masks', 'action_mask', 'actions_mask'):
        if hasattr(env, name):
            attr = getattr(env, name)
            try:
                masks = attr() if callable(attr) else attr
            except Exception:
                masks = attr
            break

    # Omit dice_keep mask from returned summary because dice keep is always fully allowed.
    masks_summary = None
    try:
        if masks is None:
            masks_summary = None
        elif isinstance(masks, (list, tuple)):
            # Common representation: [action_type_mask, dice_keep_mask, scorecat_mask]
            if len(masks) >= 3:
                # return only action_type and scorecat masks (drop dice_keep at index 1)
                masks_summary = [masks[0], masks[2]]
            else:
                # fallback: leave as-is
                masks_summary = list(masks)
        elif isinstance(masks, dict):
            # Preserve all keys except the one(s) that represent the dice_keep mask.
            # Heuristic: dice_keep mask often has length 2**5 (32) or key name 'dice_keep' / 1.
            masks_summary = {}
            for k, v in masks.items():
                try:
                    key_lower = str(k).lower()
                except Exception:
                    key_lower = ''
                is_dice_keep = False
                if key_lower in ('dice_keep', 'dicekeep', 'dice_keep_mask'):
                    is_dice_keep = True
                if k == 1 or k == '1':
                    # some implementations index subspaces by integer 0,1,2
                    is_dice_keep = True
                try:
                    if hasattr(v, '__len__') and len(v) == 2 ** 5:
                        # value length 32 strongly indicates dice_keep mask
                        is_dice_keep = True
                except Exception:
                    pass
                if not is_dice_keep:
                    masks_summary[k] = v
        else:
            masks_summary = masks
    except Exception:
        masks_summary = masks

    masks_summary = masks

    # Describe action space for frontend/debugging (hardcoded to avoid attribute access issues)
    try:
        # MultiDiscrete subspaces: [action_type (3), dice_keep (32), scorecat (num_scorecards * num_categories)]
        action_space_info = [3, 2**5, env.num_scorecards * env.num_categories]
    except Exception:
        action_space_info = str(env.action_space) if hasattr(env, 'action_space') else None

    state = {
        "dice": env.game.dice.values,
        "roll_count": env.game.dice.roll_count,
        "scorecards": {},
        "chosen": {},
        "observation": _serialize_obs(env._get_obs()),
        # expose the masks summary (dice_keep omitted) so frontend doesn't need to display it
        "action_masks": _serialize_obs(masks_summary),
        "action_space": action_space_info,
        "action_history": env_action_history[-50:],  # last 50 actions
        # expose available models and currently selected model for frontend selection UI
        "models": list_models(),
        "selected_model": selected_model,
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

def _model_predict(obs_serialized):
    """Given a serialized obs (as returned in /api/state), run model.predict on a prepared observation vector.
    Returns the raw model prediction or None if no model loaded/available."""
    global loaded_model, loaded_model_path, loaded_model_algo, selected_model
    if selected_model is None:
        return None
    # lazy-load if needed
    if loaded_model is None or loaded_model_path != selected_model:
        m, algo = _try_load_model(selected_model)
        if m is None:
            loaded_model = None
            loaded_model_algo = None
            loaded_model_path = None
            return None
        loaded_model = m
        loaded_model_algo = algo
        loaded_model_path = selected_model
    try:
        # Convert serialized obs to the env observation shape expected by policy.
        # Our observation dict keys: dice_count (6,), roll_count (scalar), scorecards (num_scorecards x num_categories), choose_locked
        # We'll flatten into a 1D vector: dice_count, roll_count, scorecards flattened row-major, choose_locked
        dice = obs_serialized.get('dice_count') or obs_serialized.get('dice') or []
        roll_count = obs_serialized.get('roll_count', 0)
        scorecards = obs_serialized.get('scorecards') or []
        choose_locked = obs_serialized.get('choose_locked', 0)
        # flatten arrays
        vec = []
        for v in dice:
            vec.append(v)
        vec.append(roll_count)
        # scorecards may be 2D list
        try:
            for row in scorecards:
                for x in row:
                    vec.append(x)
        except Exception:
            # if it's a flat list, just extend
            if isinstance(scorecards, (list, tuple)):
                vec.extend(scorecards)
        vec.append(choose_locked)
        import numpy as np
        arr = np.array(vec, dtype=float).reshape(1, -1)
        # Ask the model for deterministic action
        if hasattr(loaded_model, 'predict'):
            # decide whether to pass mask only for maskable models
            mask = _get_action_mask_from_env()
            should_pass_mask = False
            if loaded_model_algo is not None and 'maskable' in str(loaded_model_algo).lower():
                should_pass_mask = True
            else:
                try:
                    if hasattr(loaded_model, '__class__') and 'mask' in loaded_model.__class__.__name__.lower():
                        should_pass_mask = True
                except Exception:
                    pass
            try:
                if should_pass_mask and mask is not None:
                    act, _ = loaded_model.predict(arr, deterministic=True, mask=mask)
                else:
                    act, _ = loaded_model.predict(arr, deterministic=True)
                return act.tolist() if hasattr(act, 'tolist') else act
            except TypeError:
                # retry without mask
                act, _ = loaded_model.predict(arr, deterministic=True)
                return act.tolist() if hasattr(act, 'tolist') else act
        return None
    except Exception as e:
        print("Model prediction failed:", e)
        return None

@app.route('/api/predict', methods=['GET'])
def api_predict():
    pred = _predict_current_obs()
    meta = None
    if selected_model:
        try:
            p = MODELS_DIR / selected_model
            meta = {"name": selected_model, "size": p.stat().st_size, "mtime": int(p.stat().st_mtime)}
        except Exception:
            meta = {"name": selected_model}
    return jsonify({"prediction": _serialize_obs(pred), "model_meta": meta})

# Helper to obtain and flatten action masks from the environment in a consistent way
def _get_action_mask_from_env():
    """Return a flattened 1D mask suitable for MaskablePPO.predict(mask=...).
    Attempts common env attribute names and flattens list/tuple of submasks via concatenation.
    Returns None if no mask is available.
    """
    for name in ('action_mask', 'action_masks', 'actions_mask', 'actions_masks'):
        if hasattr(env, name):
            attr = getattr(env, name)
            try:
                m = attr() if callable(attr) else attr
            except Exception:
                m = attr
            # If it's a list/tuple of submasks (e.g., [atype_mask, dice_mask, scorecat_mask]), concatenate
            try:
                if isinstance(m, (list, tuple)):
                    parts = [np.asarray(x).reshape(-1) for x in m]
                    if len(parts) == 0:
                        return None
                    return np.concatenate(parts)
                # If it's a dict with numeric keys (0,1,2) or string keys, try to order keys then concatenate
                if isinstance(m, dict):
                    # sort keys to produce deterministic ordering
                    try:
                        keys = sorted(m.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
                    except Exception:
                        keys = list(m.keys())
                    parts = []
                    for k in keys:
                        try:
                            parts.append(np.asarray(m[k]).reshape(-1))
                        except Exception:
                            pass
                    if parts:
                        return np.concatenate(parts)
                    # fallback: try to convert the whole dict to an array
                    try:
                        return np.asarray(m).reshape(-1)
                    except Exception:
                        return None
                # If it's already an ndarray-like, flatten
                if hasattr(m, 'reshape') or hasattr(m, 'ravel'):
                    arr = np.asarray(m)
                    return arr.reshape(-1)
                # last resort: try to coerce to array and flatten
                arr = np.asarray(m)
                return arr.reshape(-1)
            except Exception:
                return None
    return None

# Models listing and selection endpoints
@app.route('/api/models', methods=['GET'])
def api_models():
    return jsonify({"models": list_models(), "selected": selected_model})

@app.route('/api/models/select', methods=['POST'])
def api_models_select():
    global selected_model, loaded_model, loaded_model_path, loaded_model_algo
    data = request.get_json() or {}
    name = data.get('name')
    index = data.get('index')
    files = list_models()
    if name is None and index is None:
        return jsonify({"error": "name or index required"}), 400
    if index is not None:
        try:
            idx = int(index)
        except Exception:
            return jsonify({"error": "invalid index"}), 400
        if idx < 0 or idx >= len(files):
            return jsonify({"error": "index out of range"}), 400
        selected_model = files[idx]
    else:
        if name not in files:
            return jsonify({"error": "model not found"}), 400
        selected_model = name
    # clear any previously loaded model so it will be reloaded lazily
    loaded_model = None
    loaded_model_path = None
    loaded_model_algo = None
    return jsonify({"selected": selected_model})

def _decode_action(env: JambEnv, action):
    """Decode an action (int or [action_type, dice_keep_index, scorecat_index]) into components.
    Returns a dict with:
      - action_type (0=roll,1=choose,2=score)
      - dice_keep_index (0-31)
      - dice_keep (list of 5 bits, LSB -> die 0)
      - scorecat_index (flattened scorecard*category index)
      - scorecard_idx, category_idx (computed using env.num_categories)
      - scorecard_name (one of 'down','up','free','choose' when available)
      - category_name (string from game.categories.categories when available)
    """
    # Accept integer flattened id or a 3-element action array
    if isinstance(action, int):
        # When given an int, reuse the same decoding used elsewhere
        dice_keep_size = 2 ** 5
        base = dice_keep_size * env.num_scorecards * env.num_categories
        action_type = int(action) // base
        rem = int(action) % base
        dice_keep_index = rem // (env.num_scorecards * env.num_categories)
        rem = rem % (env.num_scorecards * env.num_categories)
        scorecard_idx = rem // env.num_categories
        category_idx = rem % env.num_categories
        dice_keep = [(dice_keep_index >> i) & 1 for i in range(5)]
        scorecat_index = scorecard_idx * env.num_categories + category_idx
    else:
        # assume list-like [action_type, dice_keep_index, scorecat_index]
        try:
            action_type = int(action[0])
            dice_keep_index = int(action[1])
            scorecat_index = int(action[2])
        except Exception:
            raise ValueError("action must be int or a 3-element sequence")
        dice_keep = [(dice_keep_index >> i) & 1 for i in range(5)]
        scorecard_idx = int(scorecat_index) // env.num_categories
        category_idx = int(scorecat_index) % env.num_categories

    # Map scorecard index to known names when possible
    SCORECARD_NAMES = ['down', 'up', 'free', 'choose']
    try:
        scorecard_name = SCORECARD_NAMES[scorecard_idx] if 0 <= int(scorecard_idx) < len(SCORECARD_NAMES) else None
    except Exception:
        scorecard_name = None

    # Map category index to category name using CATEGORY_NAMES imported from game.categories
    try:
        category_name = CATEGORY_NAMES[category_idx] if 0 <= int(category_idx) < len(CATEGORY_NAMES) else None
    except Exception:
        category_name = None

    return {
        "action_type": int(action_type),
        "dice_keep_index": int(dice_keep_index),
        "dice_keep": [int(b) for b in dice_keep],
        "scorecat_index": int(scorecat_index),
        "scorecard_idx": int(scorecard_idx),
        "category_idx": int(category_idx),
        "scorecard_name": scorecard_name,
        "category_name": category_name,
    }

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=4986, debug=True)
