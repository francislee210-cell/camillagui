#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
knob.py - Phase 1: Dynamic EQ Backend Support (patched stop/start logic)
Francis Audio Lab - Added support for CamillaDSP's DynamicEq filter.
Improvements:
 - Use PID file and process-group killing to reliably stop the daemon
 - Fallback to pkill/taskkill when needed
 - Better logging (camilladsp.log) and robust path search
 - Safer start/stop even when Flask spawns multiple workers
"""
import os
import time
import math
import json
import yaml
import threading
import subprocess
import signal
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)
CONFIG_FILE = "config.yml"
MODES_FILE = "dsp_modes.json"
CONFIG_LOCK = threading.Lock()

# PID / log files
CAMILLADSP_PID_FILE = "camilladsp.pid"
CAMILLADSP_LOG = "camilladsp.log"

# FIR files expected (in same dir)
FIR_FILES = {
    "high": "mode_high_fir.wav",
    "gaming": "mode_gaming_fir.wav"
}

# --- Preset file handling ---
def load_presets():
    if os.path.exists(MODES_FILE):
        try:
            with open(MODES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    # defaults
    return {
        "1. 高音質模式": {"fir_mode": "high", "eq_bands": [], "delay_l_ms": 0.0, "delay_r_ms": 0.0},
        "2. 遊戲模式 (低延遲)": {"fir_mode": "gaming", "eq_bands": [], "delay_l_ms": 0.0, "delay_r_ms": 0.0},
        "3. 純 EQ 模式 (最低延遲)": {"fir_mode": None, "eq_bands": [], "delay_l_ms": 0.0, "delay_r_ms": 0.0}
    }

def save_presets(presets):
    with open(MODES_FILE, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2, ensure_ascii=False)

# --- utility: check process alive ---
def is_pid_running(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    else:
        return True

def read_pidfile():
    try:
        if os.path.exists(CAMILLADSP_PID_FILE):
            with open(CAMILLADSP_PID_FILE, 'r') as f:
                return int(f.read().strip())
    except Exception:
        pass
    return None

def remove_pidfile():
    try:
        if os.path.exists(CAMILLADSP_PID_FILE):
            os.remove(CAMILLADSP_PID_FILE)
    except Exception:
        pass

def kill_pid_gracefully(pid, timeout=5.0):
    """
    Try to terminate process group (if exists) or pid. Escalate to SIGKILL after timeout.
    Returns True if process no longer exists.
    """
    try:
        # First try process group kill if supported
        try:
            os.killpg(pid, signal.SIGTERM)  # if pid is PGID this will work
        except Exception:
            # try kill single pid
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass

        # wait for exit
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not is_pid_running(pid):
                return True
            time.sleep(0.1)

        # escalate
        try:
            os.killpg(pid, signal.SIGKILL)
        except Exception:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass

        # final wait short
        time.sleep(0.2)
        return not is_pid_running(pid)
    except Exception:
        return False

# --- CamillaDSP config generation and control (unchanged logic for config generation) ---
def generate_safe_config(eq_bands, fir_mode=None, delay_l_ms=0.0, delay_r_ms=0.0):
    config = {
        'devices': {
            'samplerate': 48000,
            'chunksize': 1024,
            'enable_rate_adjust': False,
            'capture': {'type': 'CoreAudio', 'device': "BlackHole 2ch", 'channels': 2},
            'playback': {'type': 'CoreAudio', 'device': "Universal Audio Thunderbolt", 'channels': 2}
        },
        'filters': {},
        'pipeline': []
    }

    # Delay filters (Time Alignment)
    config['filters']['delay_l'] = {'type': 'Delay', 'parameters': {'delay': float(delay_l_ms), 'unit': 'ms'}}
    config['filters']['delay_r'] = {'type': 'Delay', 'parameters': {'delay': float(delay_r_ms), 'unit': 'ms'}}
    config['pipeline'].extend([
        {'type': 'Filter', 'channels': [0], 'names': ['delay_l']},
        {'type': 'Filter', 'channels': [1], 'names': ['delay_r']}
    ])

    # FIR filter
    if fir_mode in FIR_FILES:
        fir_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), FIR_FILES[fir_mode])
        if os.path.exists(fir_path):
            config['filters']['fir_correction'] = {'type': 'Conv', 'parameters': {'type': 'Wav', 'filename': fir_path}}
            config['pipeline'].append({'type': 'Filter', 'channels': [0, 1], 'names': ['fir_correction']})

    # --- Dynamic & Static EQ handling ---
    static_coeffs = []
    if eq_bands:
        for i, band in enumerate(eq_bands):
            if not band.get('enabled', True):
                continue

            if band.get('dynamic', False):
                filter_name = f'dynamic_eq_{i}'
                config['filters'][filter_name] = {
                    'type': 'DynamicEq',
                    'parameters': {
                        'type': band.get('type', 'Peaking'),
                        'freq': band.get('freq', 1000),
                        'gain': band.get('gain', 0.0),
                        'q': band.get('q', 1.0),
                        'threshold': band.get('threshold', -24.0),
                        'ratio': band.get('ratio', 2.0),
                        'attack': band.get('attack', 5.0),
                        'release': band.get('release', 100.0)
                    }
                }
                config['pipeline'].append({'type': 'Filter', 'channels': [0, 1], 'names': [filter_name]})
            else:
                static_coeffs.append({
                    'freq': band.get('freq', 1000),
                    'gain': band.get('gain', 0.0),
                    'q': band.get('q', 1.0),
                    'type': band.get('type', 'Peaking')
                })

    if static_coeffs:
        config['filters']['static_peq'] = {
            'type': 'Biquad',
            'parameters': {'type': 'Parametric', 'coeffs': static_coeffs}
        }
        config['pipeline'].append({'type': 'Filter', 'channels': [0, 1], 'names': ['static_peq']})

    config['filters']['master_volume'] = {'type': 'Gain', 'parameters': {'gain': 0.0}}
    config['pipeline'].append({'type': 'Filter', 'channels': [0, 1], 'names': ['master_volume']})

    return config

# --- Start/Stop implementation using PID file and process groups ---
def find_executable_paths():
    relative_path_to_executable = "/Users/francis/camillagui/camilldsp"
    possible_paths = [
        os.path.abspath(relative_path_to_executable),
        "/opt/homebrew/bin/camilladsp",
        "/usr/local/bin/camilladsp",
        "/usr/bin/camilladsp",
        "camilladsp"  # rely on PATH
    ]
    # dedupe while preserving order
    seen = set()
    out = []
    for p in possible_paths:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out

def start_camilladsp():
    """
    Start camilladsp and write PID to CAMILLADSP_PID_FILE.
    Uses start_new_session to create a new process group so we can kill it reliably.
    """
    with CONFIG_LOCK:
        try:
            # If pidfile exists and process alive -> already running
            pid = read_pidfile()
            if pid and is_pid_running(pid):
                print(f"CamillaDSP already running (pid {pid})")
                return True
            # Ensure config exists (start with first preset)
            presets = load_presets()
            first_preset_name = next(iter(presets))
            initial_preset = presets[first_preset_name]
            cfg = generate_safe_config(
                initial_preset.get('eq_bands', []),
                initial_preset.get('fir_mode'),
                initial_preset.get('delay_l_ms', 0.0),
                initial_preset.get('delay_r_ms', 0.0)
            )
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

            # best-effort kill existing camilladsp processes
            try:
                subprocess.run(['pkill', '-9', 'camilladsp'], capture_output=True)
            except Exception:
                pass
            time.sleep(0.2)

            exe = None
            for p in find_executable_paths():
                if p == "camilladsp":
                    # rely on PATH lookup via shutil.which
                    import shutil
                    resolved = shutil.which("camilladsp")
                    if resolved:
                        exe = resolved
                        break
                else:
                    if os.path.exists(p) and os.access(p, os.X_OK):
                        exe = p
                        break

            if not exe:
                print("❌ CamillaDSP executable not found in known locations or PATH.")
                return False

            # Start process in new session -> new process group (useful to kill group)
            logf = open(CAMILLADSP_LOG, "ab")
            proc = subprocess.Popen([exe, "--port", "9090", "-w", CONFIG_FILE],
                                    stdout=logf, stderr=logf,
                                    start_new_session=True)
            # write pid file (use pgid for group-kill convenience)
            try:
                pgid = os.getpgid(proc.pid)
            except Exception:
                pgid = proc.pid
            with open(CAMILLADSP_PID_FILE, "w") as f:
                f.write(str(pgid))
            print(f"Started CamillaDSP pid={proc.pid} pgid={pgid}")
            # give a little time
            time.sleep(0.6)
            # verify running
            if is_pid_running(proc.pid):
                return True
            else:
                print("CamillaDSP process exited immediately; check camilladsp.log for details.")
                return False
        except Exception as e:
            import traceback
            traceback.print_exc()
            return False

def stop_camilladsp():
    """
    Stop CamillaDSP using pidfile first, then fallback to pkill/taskkill.
    """
    with CONFIG_LOCK:
        try:
            pid = read_pidfile()
            stopped = False
            if pid:
                print(f"Attempting to stop CamillaDSP using pid/group {pid}...")
                stopped = kill_pid_gracefully(pid, timeout=4.0)
                if stopped:
                    print("Stopped by pid/group.")
                    remove_pidfile()
                    return True
                else:
                    print("Failed to stop by pid/group; will try fallbacks.")

            # fallback: try pkill (POSIX)
            try:
                subprocess.run(['pkill', '-f', 'camilladsp'], capture_output=True)
                time.sleep(0.2)
                # re-check any leftover pid file
                pid2 = read_pidfile()
                if pid2 and not is_pid_running(pid2):
                    remove_pidfile()
                    return True
            except Exception:
                pass

            # fallback for Windows (if applicable)
            if os.name == 'nt':
                try:
                    subprocess.run(['taskkill', '/F', '/IM', 'camilladsp.exe'], capture_output=True)
                    remove_pidfile()
                    return True
                except Exception:
                    pass

            # last resort: check process list and try to kill any camilladsp occurrences individually
            try:
                # Using pgrep -> then kill pids found
                p = subprocess.run(['pgrep', '-f', 'camilladsp'], capture_output=True, text=True)
                if p.returncode == 0 and p.stdout.strip():
                    for line in p.stdout.splitlines():
                        try:
                            ppid = int(line.strip())
                            kill_pid_gracefully(ppid, timeout=2.0)
                        except Exception:
                            pass
                    remove_pidfile()
                    return True
            except Exception:
                pass

            print("Unable to stop CamillaDSP (no methods succeeded).")
            return False
        except Exception as e:
            print(f"Error stopping CamillaDSP: {e}")
            return False

def reload_config_or_restart(eq_bands, fir_mode=None, delay_l_ms=0.0, delay_r_ms=0.0):
    """Writes config and restarts CamillaDSP."""
    with CONFIG_LOCK:
        try:
            # write config first
            cfg = generate_safe_config(eq_bands, fir_mode, delay_l_ms, delay_r_ms)
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
            # restart
            stop_camilladsp()
            time.sleep(0.15)
            return start_camilladsp()
        except Exception as e:
            print(f"Error in reload_config_or_restart: {e}")
            return False

# --- Flask endpoints and UI (unchanged behavior) ---
HTML_TEMPLATE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Francis Audio Lab - DSP Modes</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial; padding: 16px; background:#0f1724; color:#e6eef8; }
    .box { background:#111827; padding:12px; border-radius:8px; margin-bottom:12px; }
    button { padding:8px 12px; border-radius:6px; border: none; background:#2563eb; color:white; cursor:pointer; }
    select, input { padding:6px; border-radius:6px; border:1px solid #334155; background:#0b1220; color:#e6eef8; }
    .row { display:flex; gap:8px; align-items:center; margin-bottom:8px; }
    .preset-item { background:#0b1220; padding:8px; border-radius:6px; margin-bottom:6px; cursor:pointer; border:1px solid #1f2937; }
    .preset-item:hover { border-color:#2563eb; }
  </style>
</head>
<body>
  <h2>Francis Audio Lab — DSP Modes</h2>
  <div class="box">
    <div class="row">
      <button onclick="startDSP()">啟動 DSP</button>
      <button onclick="stopDSP()">停止 DSP</button>
      <div id="status" style="margin-left:12px">DSP 狀態: 未啟動</div>
    </div>
    <div class="row">
      <label>FIR Mode:</label>
      <select id="fir-mode"><option value="high">High (高音質)</option><option value="gaming">Gaming (低延遲)</option><option value="none">EQ-only (無 FIR)</option></select>
    </div>
    <div class="row">
        <label>Delay L (ms):</label><input type="number" id="delay-l" step="0.001" value="0.0">
        <label>Delay R (ms):</label><input type="number" id="delay-r" step="0.001" value="0.0">
    </div>
    <div class="row">
      <input type="text" id="preset-name" placeholder="預設名稱"><button onclick="savePreset()">儲存 Preset</button>
    </div>
    <h4>Presets</h4><div id="presets"></div>
  </div>
  <div class="box">
    <h4>EQ Bands (請手動編輯 dsp_modes.json)</h4>
    <div id="bands-list">UI 暫不支援 EQ 編輯。</div>
    <div style="margin-top:12px"><button onclick="updateSettings()">更新設定</button></div>
  </div>
<script>
let currentPresetData = { eq_bands: [], fir_mode: 'high', delay_l_ms: 0.0, delay_r_ms: 0.0 };

async function refreshPresets() {
  const res = await fetch('/get_presets');
  const presets = await res.json();
  const container = document.getElementById('presets');
  container.innerHTML = '';
  for (const [name, data] of Object.entries(presets)) {
    const el = document.createElement('div');
    el.className = 'preset-item';
    const delayText = `L: ${data.delay_l_ms || 0}ms, R: ${data.delay_r_ms || 0}ms`;
    el.innerHTML = `<strong>${name}</strong><div style="font-size:12px;color:#93c5fd">FIR: ${data.fir_mode || 'None'} | Bands: ${data.eq_bands?.length || 0} | ${delayText}</div>`;
    el.onclick = () => loadPreset(name);
    container.appendChild(el);
  }
}

async function startDSP(){
  const res = await fetch('/start');
  const r = await res.json();
  document.getElementById('status').innerText = r.message;
}

async function stopDSP(){
  const res = await fetch('/stop');
  const r = await res.json();
  document.getElementById('status').innerText = r.message;
}

function getUIData() {
    return {
        fir_mode: document.getElementById('fir-mode').value === 'none' ? null : document.getElementById('fir-mode').value,
        delay_l_ms: parseFloat(document.getElementById('delay-l').value) || 0.0,
        delay_r_ms: parseFloat(document.getElementById('delay-r').value) || 0.0,
        eq_bands: currentPresetData.eq_bands
    };
}

async function savePreset(){
  const name = document.getElementById('preset-name').value;
  if (!name) return alert('請輸入預設名稱');
  const dataToSave = getUIData();
  dataToSave.name = name;
  const res = await fetch('/save_preset', {
    method:'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(dataToSave)
  });
  const j = await res.json();
  alert(j.message);
  document.getElementById('preset-name').value = '';
  await refreshPresets();
}

async function loadPreset(name){
  const res = await fetch('/load_preset/' + encodeURIComponent(name));
  const j = await res.json();
  if (j.status === 'success') {
    currentPresetData = j.data;
    document.getElementById('fir-mode').value = currentPresetData.fir_mode || 'none';
    document.getElementById('delay-l').value = currentPresetData.delay_l_ms || 0.0;
    document.getElementById('delay-r').value = currentPresetData.delay_r_ms || 0.0;
    alert('已載入: ' + name);
  } else {
    alert(j.message || '載入失敗');
  }
}

async function updateSettings(){
  const dataToUpdate = getUIData();
  const res = await fetch('/update_settings', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify(dataToUpdate)
  });
  const j = await res.json();
  alert(j.message);
}

window.onload = refreshPresets;
</script>
</body>
</html>
"""

@app.route('/')
def index(): return render_template_string(HTML_TEMPLATE)

@app.route('/start')
def start_route():
    ok = start_camilladsp()
    return jsonify({'message': '✅ DSP 已啟動' if ok else '❌ DSP 啟動失敗'})

@app.route('/stop')
def stop_route():
    ok = stop_camilladsp()
    return jsonify({'message': '⏹️ DSP 已停止' if ok else '⚠️ DSP 停止失敗'})

@app.route('/get_presets')
def get_presets_route(): return jsonify(load_presets())

@app.route('/load_preset/<preset_name>')
def load_preset_route(preset_name):
    try:
        presets = load_presets()
        mode = presets.get(preset_name)
        if not mode:
            return jsonify({'status': 'error', 'message': '找不到此 preset'})

        ok = reload_config_or_restart(
            mode.get('eq_bands', []),
            mode.get('fir_mode'),
            mode.get('delay_l_ms', 0.0),
            mode.get('delay_r_ms', 0.0)
        )
        if ok:
            return jsonify({'status': 'success', 'data': mode})
        else:
            return jsonify({'status': 'error', 'message': '套用設定失敗'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/save_preset', methods=['POST'])
def save_preset_route():
    try:
        data = request.json
        name = data['name']
        presets = load_presets()
        presets[name] = {
            'fir_mode': data.get('fir_mode'),
            'eq_bands': data.get('eq_bands', []),
            'delay_l_ms': data.get('delay_l_ms', 0.0),
            'delay_r_ms': data.get('delay_r_ms', 0.0)
        }
        save_presets(presets)
        return jsonify({'status': 'success', 'message': f'已儲存 {name}'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/update_settings', methods=['POST'])
def update_settings_route():
    try:
        data = request.json
        ok = reload_config_or_restart(
            data.get('eq_bands', []),
            data.get('fir_mode'),
            data.get('delay_l_ms', 0.0),
            data.get('delay_r_ms', 0.0)
        )
        return jsonify({'status': 'success', 'message': '✅ 設定已更新' if ok else '❌ 更新失敗'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'更新失敗: {e}'})

# --- main ---
if __name__ == '__main__':
    print("Francis Audio Lab - knob.py (Phase 1: Dynamic EQ Backend) starting...")
    if not os.path.exists(MODES_FILE):
        save_presets(load_presets())
    # Use reloader False so PID semantics are simpler; app already uses CONFIG_LOCK
    app.run(host='0.0.0.0', port=8080, debug=False, use_reloader=False)