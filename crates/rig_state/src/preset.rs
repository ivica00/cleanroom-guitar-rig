//! Serializable JSON guitar rig presets (factory + user presets).

use crate::bridge::ParamBridge;
use crate::params::{
    AmpChoice, BoolParamId, CabChoice, FloatParamId, PreFxChoice, QualityChoice,
};
use dsp_core::amp_genome::{AmpArchetype, AmpParams};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigPreset {
    pub name: String,
    #[serde(default)]
    pub bypass: bool,
    #[serde(default)]
    pub input_gain_db: f32,
    #[serde(default)]
    pub auto_hum: bool,
    #[serde(default = "def_gate")]
    pub gate_amount: f32,
    #[serde(default)]
    pub semitones: i32,
    #[serde(default)]
    pub prefx_mode: PreFxChoice,
    #[serde(default = "def_prefx_drive")]
    pub prefx_drive: f32,
    #[serde(default)]
    pub amp_type: AmpChoice,
    #[serde(default)]
    pub amp_quality: QualityChoice,
    pub gain: f32,
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub tight: f32,
    pub master: f32,
    pub resonance: f32,
    pub presence: f32,
    #[serde(default)]
    pub clarity: f32,
    pub output: f32,
    #[serde(default)]
    pub cab_preset: CabChoice,
    #[serde(default)]
    pub cab_bypass: bool,
    #[serde(default)]
    pub impedance_depth: f32,
    #[serde(default)]
    pub speaker_drive: f32,
    #[serde(default)]
    pub room_mix: f32,
}

fn def_gate() -> f32 {
    0.35
}
fn def_prefx_drive() -> f32 {
    0.25
}

impl RigPreset {
    /// Capture current state from any `ParamBridge` implementation.
    pub fn from_bridge(name: impl Into<String>, bridge: &dyn ParamBridge) -> Self {
        Self {
            name: name.into(),
            bypass: bridge.get_bool(BoolParamId::Bypass),
            input_gain_db: bridge.float_plain(FloatParamId::InputGainDb),
            auto_hum: bridge.get_bool(BoolParamId::AutoHum),
            gate_amount: bridge.float_plain(FloatParamId::GateAmount),
            semitones: bridge.get_semitones(),
            prefx_mode: bridge.get_prefx(),
            prefx_drive: bridge.float_plain(FloatParamId::PreFxDrive),
            amp_type: bridge.get_amp(),
            amp_quality: bridge.get_quality(),
            gain: bridge.float_plain(FloatParamId::Gain),
            bass: bridge.float_plain(FloatParamId::Bass),
            mid: bridge.float_plain(FloatParamId::Mid),
            treble: bridge.float_plain(FloatParamId::Treble),
            tight: bridge.float_plain(FloatParamId::Tight),
            master: bridge.float_plain(FloatParamId::Master),
            resonance: bridge.float_plain(FloatParamId::Resonance),
            presence: bridge.float_plain(FloatParamId::Presence),
            clarity: bridge.float_plain(FloatParamId::Clarity),
            output: bridge.float_plain(FloatParamId::Output),
            cab_preset: bridge.get_cab(),
            cab_bypass: bridge.get_bool(BoolParamId::CabBypass),
            impedance_depth: bridge.float_plain(FloatParamId::ImpedanceDepth),
            speaker_drive: bridge.float_plain(FloatParamId::SpeakerDrive),
            room_mix: bridge.float_plain(FloatParamId::RoomMix),
        }
    }

    /// Apply this preset to any `ParamBridge` (preserving user's Input Gain and Amp Quality
    /// unless desired, while updating full amp/cab/FX tone).
    pub fn apply_to_bridge(&self, bridge: &dyn ParamBridge) {
        let set_f = |id: FloatParamId, plain: f32| {
            bridge.begin_float(id);
            bridge.set_float_norm(id, id.spec().plain_to_norm(plain));
            bridge.end_float(id);
        };

        bridge.set_bool(BoolParamId::Bypass, self.bypass);
        bridge.set_bool(BoolParamId::AutoHum, self.auto_hum);
        set_f(FloatParamId::GateAmount, self.gate_amount);
        bridge.set_semitones(self.semitones);
        bridge.set_prefx(self.prefx_mode);
        set_f(FloatParamId::PreFxDrive, self.prefx_drive);
        bridge.set_amp(self.amp_type);
        set_f(FloatParamId::Gain, self.gain);
        set_f(FloatParamId::Bass, self.bass);
        set_f(FloatParamId::Mid, self.mid);
        set_f(FloatParamId::Treble, self.treble);
        set_f(FloatParamId::Tight, self.tight);
        set_f(FloatParamId::Master, self.master);
        set_f(FloatParamId::Resonance, self.resonance);
        set_f(FloatParamId::Presence, self.presence);
        set_f(FloatParamId::Clarity, self.clarity);
        set_f(FloatParamId::Output, self.output);
        bridge.set_cab(self.cab_preset);
        bridge.set_bool(BoolParamId::CabBypass, self.cab_bypass);
        set_f(FloatParamId::ImpedanceDepth, self.impedance_depth);
        set_f(FloatParamId::SpeakerDrive, self.speaker_drive);
        set_f(FloatParamId::RoomMix, self.room_mix);
    }

    pub fn factory_for_amp(amp: AmpChoice) -> Self {
        let dsp_p = AmpParams::preset(match amp {
            AmpChoice::Clean => AmpArchetype::Clean,
            AmpChoice::Crunch => AmpArchetype::Crunch,
            AmpChoice::Rhythm => AmpArchetype::Rhythm,
            AmpChoice::Lead => AmpArchetype::Lead,
        });
        let (name, prefx, cab, room) = match amp {
            AmpChoice::Clean => ("Factory: Boutique Clean", PreFxChoice::Off, CabChoice::Open2x12, 0.12),
            AmpChoice::Crunch => ("Factory: British Crunch", PreFxChoice::Off, CabChoice::Modern4x12, 0.08),
            AmpChoice::Rhythm => ("Factory: Modern Rhythm", PreFxChoice::Off, CabChoice::Modern4x12, 0.0),
            AmpChoice::Lead => ("Factory: Liquid Lead", PreFxChoice::TsOverdrive, CabChoice::Modern4x12, 0.15),
        };
        Self {
            name: name.to_owned(),
            bypass: false,
            input_gain_db: 0.0,
            auto_hum: false,
            gate_amount: if amp == AmpChoice::Clean { 0.15 } else { 0.35 },
            semitones: 0,
            prefx_mode: prefx,
            prefx_drive: 0.25,
            amp_type: amp,
            amp_quality: QualityChoice::Full,
            gain: dsp_p.gain,
            bass: dsp_p.bass,
            mid: dsp_p.mid,
            treble: dsp_p.treble,
            tight: dsp_p.tight,
            master: dsp_p.master,
            resonance: dsp_p.resonance,
            presence: dsp_p.presence,
            clarity: dsp_p.clarity,
            output: dsp_p.output,
            cab_preset: cab,
            cab_bypass: false,
            impedance_depth: 0.0,
            speaker_drive: 0.0,
            room_mix: room,
        }
    }
}

pub fn factory_presets() -> Vec<RigPreset> {
    AmpChoice::ALL
        .iter()
        .map(|&a| RigPreset::factory_for_amp(a))
        .collect()
}

pub fn sanitize_preset_filename(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "preset".to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub fn save_preset_to_path(path: &Path, preset: &RigPreset) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create presets dir: {e}"))?;
        }
    }
    let json = serde_json::to_string_pretty(preset).map_err(|e| format!("serialize preset: {e}"))?;
    std::fs::write(path, json).map_err(|e| format!("write preset: {e}"))
}

pub fn load_preset_from_path(path: &Path) -> Result<RigPreset, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read preset: {e}"))?;
    serde_json::from_str::<RigPreset>(&raw).map_err(|e| format!("parse preset: {e}"))
}

pub fn list_user_presets(dir: &Path) -> Vec<(PathBuf, RigPreset)> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(preset) = load_preset_from_path(&p) {
                out.push((p, preset));
            }
        }
    }
    out.sort_by(|a, b| a.1.name.to_lowercase().cmp(&b.1.name.to_lowercase()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::AtomicRigParams;

    #[test]
    fn test_preset_json_roundtrip_and_bridge_apply() {
        let presets = factory_presets();
        assert_eq!(presets.len(), 4);

        let store = AtomicRigParams::default();
        let lead = &presets[3];
        lead.apply_to_bridge(&store);
        assert_eq!(store.get_amp(), AmpChoice::Lead);
        assert_eq!(store.get_prefx(), PreFxChoice::TsOverdrive);
        assert!((store.get_float_plain(FloatParamId::Gain) - lead.gain).abs() < 1e-5);

        let dir = std::env::temp_dir().join("cleanroom_rig_preset_test");
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(format!("{}.json", sanitize_preset_filename("My Lead / 01")));
        let captured = RigPreset::from_bridge("My Lead / 01", &store);
        save_preset_to_path(&path, &captured).expect("save preset");
        let loaded = load_preset_from_path(&path).expect("load preset");
        assert_eq!(loaded, captured);
        assert_eq!(list_user_presets(&dir).len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
