//! Lightweight Embedded Touch Web Remote (`--features web-remote`) for Headless Raspberry Pi 5.
//!
//! Serves a self-contained dark-studio control surface on `http://<rpi5-ip>:<port>` so you can
//! control amp model, boost, bypass, and all 8 faceplate knobs from any phone or tablet browser
//! without attaching a monitor to your Raspberry Pi 5 pedalboard.

#![cfg(feature = "web-remote")]

use rig_audio::StandaloneAudioController;
use rig_state::{
    AmpChoice, AtomicRigParams, BoolParamId, CabChoice, FloatParamId, ParamBridge, PreFxChoice,
    QualityChoice, UiTelemetry,
};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

pub struct WebRemoteGuard {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for WebRemoteGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Serialize)]
struct StateDto {
    amp: u8,
    quality: u8,
    prefx: u8,
    cab: u8,
    bypass: bool,
    cab_bypass: bool,
    auto_hum: bool,
    semitones: i32,
    gain: f32,
    bass: f32,
    mid: f32,
    treble: f32,
    presence: f32,
    resonance: f32,
    master: f32,
    output: f32,
    cpu_pct: f32,
    xruns: u32,
    sample_rate: u32,
}

#[derive(Deserialize)]
struct ParamUpdateDto {
    key: String,
    value: f32,
}

const REMOTE_HTML: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CleanRoom Rig Remote</title>
<style>
body{margin:0;background:#12141a;color:#ecf0f8;font-family:system-ui,sans-serif;padding:14px}
h1{font-size:15px;color:#f59e0b;margin:0 0 10px;letter-spacing:1px}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
button{background:#1b1e28;color:#ecf0f8;border:1px solid #2a2f3d;border-radius:6px;padding:10px 14px;font-weight:600;cursor:pointer}
button.on{background:#f59e0b;color:#101218;border-color:#f59e0b}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.card{background:#1b1e28;border:1px solid #2a2f3d;border-radius:8px;padding:10px}
.card label{display:flex;justify-content:space-between;font-size:12px;color:#949eb2;margin-bottom:6px}
input[type=range]{width:100%;accent-color:#f59e0b}
#stat{font-size:12px;color:#949eb2;margin-bottom:10px;font-family:monospace}
</style></head><body>
<h1>CLEANROOM GUITAR RIG · REMOTE</h1>
<div id="stat">Connecting...</div>
<div class="row" id="amps"></div>
<div class="row" id="toggles"></div>
<div class="grid" id="knobs"></div>
<script>
const AMPS=['Clean','Crunch','Rhythm','Lead'];
const KNOBS=[['gain','Gain'],['bass','Bass'],['mid','Mid'],['treble','Treble'],['presence','Presence'],['resonance','Resonance'],['master','Master'],['output','Output']];
async function send(key,value){await fetch('/api/param',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key,value})});refresh();}
async function refresh(){
  const s=await (await fetch('/api/state')).json();
  document.getElementById('stat').textContent=`DSP CPU: ${s.cpu_pct.toFixed(1)}% · XRUNs: ${s.xruns} · ${s.sample_rate} Hz`;
  document.getElementById('amps').innerHTML=AMPS.map((n,i)=>`<button class="${s.amp===i?'on':''}" onclick="send('amp',${i})">${n}</button>`).join('');
  document.getElementById('toggles').innerHTML=
    `<button class="${s.prefx>0?'on':''}" onclick="send('prefx',${s.prefx>0?0:1})">Boost TS</button>`+
    `<button class="${s.quality===0?'on':''}" onclick="send('quality',${s.quality===0?1:0})">${s.quality===0?'A2-Full':'A2-Lite'}</button>`+
    `<button class="${!s.bypass?'on':''}" onclick="send('bypass',${s.bypass?0:1})">${s.bypass?'BYPASSED':'POWER ON'}</button>`+
    `<button class="${!s.cab_bypass?'on':''}" onclick="send('cab_bypass',${s.cab_bypass?0:1})">${s.cab_bypass?'CAB OFF':'CAB ON'}</button>`;
  const kg=document.getElementById('knobs');
  if(!kg.children.length){
    kg.innerHTML=KNOBS.map(([k,l])=>`<div class="card"><label><span>${l}</span><span id="v_${k}"></span></label><input id="r_${k}" type="range" min="0" max="1" step="0.01" oninput="send('${k}',parseFloat(this.value))"></div>`).join('');
  }
  for(const [k] of KNOBS){
    const r=document.getElementById('r_'+k);
    if(document.activeElement!==r) r.value=s[k];
    document.getElementById('v_'+k).textContent=Math.round(s[k]*100)+'%';
  }
}
refresh(); setInterval(refresh, 1000);
</script></body></html>"#;

pub fn spawn_web_remote(
    port: u16,
    params: Arc<AtomicRigParams>,
    telemetry: Arc<UiTelemetry>,
    audio: Arc<StandaloneAudioController>,
) -> Option<WebRemoteGuard> {
    let bind_addr = format!("0.0.0.0:{port}");
    let server = match tiny_http::Server::http(&bind_addr) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Web remote could not bind {bind_addr}: {e}");
            return None;
        }
    };
    println!("CleanRoom Web Remote listening on http://{bind_addr}");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_c = stop.clone();

    let handle = std::thread::Builder::new()
        .name("web-remote".to_owned())
        .spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                let Ok(Some(mut req)) = server.recv_timeout(std::time::Duration::from_millis(200))
                else {
                    continue;
                };
                let url = req.url().to_owned();
                if url == "/" || url == "/index.html" {
                    let hdr = tiny_http::Header::from_bytes(
                        b"Content-Type",
                        b"text/html; charset=utf-8",
                    )
                    .unwrap();
                    let _ = req.respond(tiny_http::Response::from_string(REMOTE_HTML).with_header(hdr));
                } else if url == "/api/state" {
                    let snap = audio.snapshot();
                    let dto = StateDto {
                        amp: params.get_amp().as_u8(),
                        quality: params.get_quality().as_u8(),
                        prefx: params.get_prefx().as_u8(),
                        cab: params.get_cab().as_u8(),
                        bypass: params.get_bool(BoolParamId::Bypass),
                        cab_bypass: params.get_bool(BoolParamId::CabBypass),
                        auto_hum: params.get_bool(BoolParamId::AutoHum),
                        semitones: params.get_semitones(),
                        gain: params.float_norm(FloatParamId::Gain),
                        bass: params.float_norm(FloatParamId::Bass),
                        mid: params.float_norm(FloatParamId::Mid),
                        treble: params.float_norm(FloatParamId::Treble),
                        presence: params.float_norm(FloatParamId::Presence),
                        resonance: params.float_norm(FloatParamId::Resonance),
                        master: params.float_norm(FloatParamId::Master),
                        output: params.float_norm(FloatParamId::Output),
                        cpu_pct: telemetry.cpu_load_pct(),
                        xruns: telemetry.xruns(),
                        sample_rate: snap.active_sample_rate,
                    };
                    let body = serde_json::to_string(&dto).unwrap_or_else(|_| "{}".to_owned());
                    let hdr = tiny_http::Header::from_bytes(b"Content-Type", b"application/json")
                        .unwrap();
                    let _ = req.respond(tiny_http::Response::from_string(body).with_header(hdr));
                } else if url == "/api/param" {
                    let mut body = String::new();
                    let _ = req.as_reader().read_to_string(&mut body);
                    if let Ok(upd) = serde_json::from_str::<ParamUpdateDto>(&body) {
                        apply_remote_update(&params, &upd.key, upd.value);
                    }
                    let _ = req.respond(tiny_http::Response::from_string("{\"ok\":true}"));
                } else {
                    let _ = req.respond(
                        tiny_http::Response::from_string("Not Found").with_status_code(404),
                    );
                }
            }
        })
        .ok();

    Some(WebRemoteGuard { stop, handle })
}

fn apply_remote_update(params: &AtomicRigParams, key: &str, value: f32) {
    match key {
        "amp" => params.set_amp(AmpChoice::from_u8(value.round().clamp(0.0, 3.0) as u8)),
        "quality" => params.set_quality(QualityChoice::from_u8(value.round().clamp(0.0, 1.0) as u8)),
        "prefx" => params.set_prefx(PreFxChoice::from_u8(value.round().clamp(0.0, 2.0) as u8)),
        "cab" => params.set_cab(CabChoice::from_u8(value.round().clamp(0.0, 1.0) as u8)),
        "bypass" => params.set_bool(BoolParamId::Bypass, value >= 0.5),
        "cab_bypass" => params.set_bool(BoolParamId::CabBypass, value >= 0.5),
        "auto_hum" => params.set_bool(BoolParamId::AutoHum, value >= 0.5),
        "semitones" => params.set_semitones(value.round() as i32),
        other => {
            if let Some(id) = FloatParamId::from_id(other) {
                params.set_float_norm(id, value);
            }
        }
    }
}
