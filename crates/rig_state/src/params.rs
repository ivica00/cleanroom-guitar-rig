//! Platform-agnostic parameter descriptors and lock-free `AtomicRigParams` store.

use crate::bridge::ParamBridge;
use dsp_core::amp_genome::AmpArchetype;
use dsp_core::living_cab::CabPreset;
use dsp_core::nam_a2::NamA2Quality;
use dsp_core::prefx::PreFxMode;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AmpChoice {
    Clean,
    Crunch,
    #[default]
    Rhythm,
    Lead,
}

impl AmpChoice {
    pub const ALL: [Self; 4] = [Self::Clean, Self::Crunch, Self::Rhythm, Self::Lead];

    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Clean => 0,
            Self::Crunch => 1,
            Self::Rhythm => 2,
            Self::Lead => 3,
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Clean,
            1 => Self::Crunch,
            3 => Self::Lead,
            _ => Self::Rhythm,
        }
    }

    #[inline]
    pub const fn to_dsp(self) -> AmpArchetype {
        match self {
            Self::Clean => AmpArchetype::Clean,
            Self::Crunch => AmpArchetype::Crunch,
            Self::Rhythm => AmpArchetype::Rhythm,
            Self::Lead => AmpArchetype::Lead,
        }
    }

    #[inline]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Crunch => "crunch",
            Self::Rhythm => "rhythm",
            Self::Lead => "lead",
        }
    }

    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Clean => "Clean (Fender)",
            Self::Crunch => "Crunch (Marshall)",
            Self::Rhythm => "Rhythm (Modern)",
            Self::Lead => "Lead (Liquid)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum QualityChoice {
    #[default]
    Full,
    Lite,
}

impl QualityChoice {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Full => 0,
            Self::Lite => 1,
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Lite,
            _ => Self::Full,
        }
    }

    #[inline]
    pub const fn to_dsp(self) -> NamA2Quality {
        match self {
            Self::Full => NamA2Quality::Full,
            Self::Lite => NamA2Quality::Lite,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PreFxChoice {
    #[default]
    Off,
    TsOverdrive,
    TightBoost,
}

impl PreFxChoice {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::TsOverdrive => 1,
            Self::TightBoost => 2,
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::TsOverdrive,
            2 => Self::TightBoost,
            _ => Self::Off,
        }
    }

    #[inline]
    pub const fn to_dsp(self) -> PreFxMode {
        match self {
            Self::Off => PreFxMode::Off,
            Self::TsOverdrive => PreFxMode::TsOverdrive,
            Self::TightBoost => PreFxMode::TightBoost,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CabChoice {
    #[default]
    Modern4x12,
    Open2x12,
}

impl CabChoice {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Modern4x12 => 0,
            Self::Open2x12 => 1,
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Open2x12,
            _ => Self::Modern4x12,
        }
    }

    #[inline]
    pub const fn to_dsp(self) -> CabPreset {
        match self {
            Self::Modern4x12 => CabPreset::ModernRhythm4x12,
            Self::Open2x12 => CabPreset::CleanOpen2x12,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamUnit {
    Decibels,
    Percent,
    Unitless,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatParamSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    pub step: Option<f32>,
    pub unit: ParamUnit,
}

impl FloatParamSpec {
    #[inline]
    pub fn plain_to_norm(self, plain: f32) -> f32 {
        let span = (self.max - self.min).max(1e-6);
        ((plain - self.min) / span).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn norm_to_plain(self, norm: f32) -> f32 {
        let raw = self.min + norm.clamp(0.0, 1.0) * (self.max - self.min);
        let stepped = match self.step {
            Some(s) if s > 0.0 => (raw / s).round() * s,
            _ => raw,
        };
        stepped.clamp(self.min, self.max)
    }

    #[inline]
    pub fn default_norm(self) -> f32 {
        self.plain_to_norm(self.default)
    }

    pub fn format_display(self, plain: f32) -> String {
        match self.unit {
            ParamUnit::Decibels => format!("{plain:.1} dB"),
            ParamUnit::Percent => format!("{:.0}%", (plain * 100.0).round()),
            ParamUnit::Unitless => format!("{plain:.2}"),
        }
    }

    pub fn format_compact(self, plain: f32) -> String {
        match self.unit {
            ParamUnit::Decibels => format!("{plain:.1} dB"),
            ParamUnit::Percent => format!("{:.0}%", (plain * 100.0).round()),
            ParamUnit::Unitless => format!("{:.0}%", (plain * 100.0).round()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum FloatParamId {
    InputGainDb = 0,
    GateAmount = 1,
    PreFxDrive = 2,
    Gain = 3,
    Bass = 4,
    Mid = 5,
    Treble = 6,
    Tight = 7,
    Master = 8,
    Resonance = 9,
    Presence = 10,
    Clarity = 11,
    Output = 12,
    ImpedanceDepth = 13,
    SpeakerDrive = 14,
    RoomMix = 15,
}

impl FloatParamId {
    pub const COUNT: usize = 16;

    pub const ALL: [Self; Self::COUNT] = [
        Self::InputGainDb,
        Self::GateAmount,
        Self::PreFxDrive,
        Self::Gain,
        Self::Bass,
        Self::Mid,
        Self::Treble,
        Self::Tight,
        Self::Master,
        Self::Resonance,
        Self::Presence,
        Self::Clarity,
        Self::Output,
        Self::ImpedanceDepth,
        Self::SpeakerDrive,
        Self::RoomMix,
    ];

    /// Ordered 8 faceplate knobs matching `AmpLayoutSpec::knobs`.
    pub const FACEPLATE_KNOBS: [Self; 8] = [
        Self::Gain,
        Self::Bass,
        Self::Mid,
        Self::Treble,
        Self::Presence,
        Self::Resonance,
        Self::Master,
        Self::Output,
    ];

    pub const fn spec(self) -> FloatParamSpec {
        match self {
            Self::InputGainDb => FloatParamSpec {
                id: "input_gain",
                name: "Input Gain",
                min: -12.0,
                max: 12.0,
                default: 0.0,
                step: Some(0.1),
                unit: ParamUnit::Decibels,
            },
            Self::GateAmount => FloatParamSpec {
                id: "gate_amount",
                name: "Noise Gate",
                min: 0.0,
                max: 1.0,
                default: 0.35,
                step: None,
                unit: ParamUnit::Percent,
            },
            Self::PreFxDrive => FloatParamSpec {
                id: "prefx_drive",
                name: "Pre-FX Drive",
                min: 0.0,
                max: 1.0,
                default: 0.25,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Gain => FloatParamSpec {
                id: "gain",
                name: "Gain",
                min: 0.0,
                max: 1.0,
                default: 0.437,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Bass => FloatParamSpec {
                id: "bass",
                name: "Bass",
                min: 0.0,
                max: 1.0,
                default: 0.629,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Mid => FloatParamSpec {
                id: "mid",
                name: "Mid",
                min: 0.0,
                max: 1.0,
                default: 0.387,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Treble => FloatParamSpec {
                id: "treble",
                name: "Treble",
                min: 0.0,
                max: 1.0,
                default: 0.539,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Tight => FloatParamSpec {
                id: "tight",
                name: "Tight",
                min: 0.0,
                max: 1.0,
                default: 0.55,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Master => FloatParamSpec {
                id: "master",
                name: "Master",
                min: 0.0,
                max: 1.0,
                default: 0.356,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Resonance => FloatParamSpec {
                id: "resonance",
                name: "Resonance",
                min: 0.0,
                max: 1.0,
                default: 0.681,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Presence => FloatParamSpec {
                id: "presence",
                name: "Presence",
                min: 0.0,
                max: 1.0,
                default: 0.421,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Clarity => FloatParamSpec {
                id: "clarity",
                name: "HD Clarity",
                min: 0.0,
                max: 1.0,
                default: 0.0,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::Output => FloatParamSpec {
                id: "output",
                name: "Output",
                min: 0.0,
                max: 1.2,
                default: 0.864,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::ImpedanceDepth => FloatParamSpec {
                id: "impedance",
                name: "Speaker Impedance",
                min: 0.0,
                max: 1.0,
                default: 0.0,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::SpeakerDrive => FloatParamSpec {
                id: "spk_drive",
                name: "Speaker Dynamics",
                min: 0.0,
                max: 1.0,
                default: 0.0,
                step: None,
                unit: ParamUnit::Unitless,
            },
            Self::RoomMix => FloatParamSpec {
                id: "room_mix",
                name: "Room Mix",
                min: 0.0,
                max: 1.0,
                default: 0.0,
                step: None,
                unit: ParamUnit::Unitless,
            },
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|p| p.spec().id == id)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoolParamId {
    Bypass,
    PickupCalib,
    AutoHum,
    CabBypass,
}

/// Lock-free atomic parameter store shared between Standalone UI, Audio Callbacks,
/// MIDI footswitch controllers, and Web Remote API. Zero locks, zero allocations!
pub struct AtomicRigParams {
    floats: [AtomicU32; FloatParamId::COUNT],
    bypass: AtomicBool,
    pickup_calib: AtomicBool,
    auto_hum: AtomicBool,
    cab_bypass: AtomicBool,
    semitones: AtomicI32,
    amp_type: AtomicU8,
    amp_quality: AtomicU8,
    prefx_mode: AtomicU8,
    cab_preset: AtomicU8,
}

impl Default for AtomicRigParams {
    fn default() -> Self {
        let floats = std::array::from_fn(|i| {
            let def = FloatParamId::ALL[i].spec().default;
            AtomicU32::new(def.to_bits())
        });
        Self {
            floats,
            bypass: AtomicBool::new(false),
            pickup_calib: AtomicBool::new(false),
            auto_hum: AtomicBool::new(false),
            cab_bypass: AtomicBool::new(false),
            semitones: AtomicI32::new(0),
            amp_type: AtomicU8::new(AmpChoice::Rhythm.as_u8()),
            amp_quality: AtomicU8::new(QualityChoice::Full.as_u8()),
            prefx_mode: AtomicU8::new(PreFxChoice::Off.as_u8()),
            cab_preset: AtomicU8::new(CabChoice::Modern4x12.as_u8()),
        }
    }
}

impl AtomicRigParams {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn get_float_plain(&self, id: FloatParamId) -> f32 {
        f32::from_bits(self.floats[id as usize].load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_float_plain(&self, id: FloatParamId, plain: f32) {
        let spec = id.spec();
        // NaN survives `clamp()` and would otherwise poison downstream DSP state.
        let finite = if plain.is_finite() { plain } else { spec.default };
        let clamped = finite.clamp(spec.min, spec.max);
        let final_v = match spec.step {
            Some(s) if s > 0.0 => ((clamped / s).round() * s).clamp(spec.min, spec.max),
            _ => clamped,
        };
        self.floats[id as usize].store(final_v.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn get_bool(&self, id: BoolParamId) -> bool {
        match id {
            BoolParamId::Bypass => self.bypass.load(Ordering::Relaxed),
            BoolParamId::PickupCalib => self.pickup_calib.load(Ordering::Relaxed),
            BoolParamId::AutoHum => self.auto_hum.load(Ordering::Relaxed),
            BoolParamId::CabBypass => self.cab_bypass.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub fn set_bool(&self, id: BoolParamId, v: bool) {
        match id {
            BoolParamId::Bypass => self.bypass.store(v, Ordering::Relaxed),
            BoolParamId::PickupCalib => self.pickup_calib.store(v, Ordering::Relaxed),
            BoolParamId::AutoHum => self.auto_hum.store(v, Ordering::Relaxed),
            BoolParamId::CabBypass => self.cab_bypass.store(v, Ordering::Relaxed),
        }
    }

    #[inline]
    pub fn get_semitones(&self) -> i32 {
        self.semitones.load(Ordering::Relaxed).clamp(-12, 12)
    }

    #[inline]
    pub fn set_semitones(&self, st: i32) {
        self.semitones.store(st.clamp(-12, 12), Ordering::Relaxed);
    }

    #[inline]
    pub fn get_amp(&self) -> AmpChoice {
        AmpChoice::from_u8(self.amp_type.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_amp(&self, choice: AmpChoice) {
        self.amp_type.store(choice.as_u8(), Ordering::Relaxed);
    }

    #[inline]
    pub fn get_quality(&self) -> QualityChoice {
        QualityChoice::from_u8(self.amp_quality.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_quality(&self, choice: QualityChoice) {
        self.amp_quality.store(choice.as_u8(), Ordering::Relaxed);
    }

    #[inline]
    pub fn get_prefx(&self) -> PreFxChoice {
        PreFxChoice::from_u8(self.prefx_mode.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_prefx(&self, choice: PreFxChoice) {
        self.prefx_mode.store(choice.as_u8(), Ordering::Relaxed);
    }

    #[inline]
    pub fn get_cab(&self) -> CabChoice {
        CabChoice::from_u8(self.cab_preset.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_cab(&self, choice: CabChoice) {
        self.cab_preset.store(choice.as_u8(), Ordering::Relaxed);
    }
}

impl ParamBridge for AtomicRigParams {
    #[inline]
    fn float_norm(&self, id: FloatParamId) -> f32 {
        id.spec().plain_to_norm(self.get_float_plain(id))
    }

    #[inline]
    fn float_unmodulated_norm(&self, id: FloatParamId) -> f32 {
        self.float_norm(id)
    }

    #[inline]
    fn float_plain(&self, id: FloatParamId) -> f32 {
        self.get_float_plain(id)
    }

    #[inline]
    fn float_default_norm(&self, id: FloatParamId) -> f32 {
        id.spec().default_norm()
    }

    fn float_display(&self, id: FloatParamId) -> String {
        id.spec().format_display(self.get_float_plain(id))
    }

    fn float_compact_display(&self, id: FloatParamId) -> String {
        id.spec().format_compact(self.get_float_plain(id))
    }

    #[inline]
    fn begin_float(&self, _id: FloatParamId) {}

    #[inline]
    fn set_float_norm(&self, id: FloatParamId, norm: f32) {
        let plain = id.spec().norm_to_plain(norm);
        self.set_float_plain(id, plain);
    }

    #[inline]
    fn end_float(&self, _id: FloatParamId) {}

    #[inline]
    fn get_bool(&self, id: BoolParamId) -> bool {
        AtomicRigParams::get_bool(self, id)
    }

    #[inline]
    fn set_bool(&self, id: BoolParamId, value: bool) {
        AtomicRigParams::set_bool(self, id, value);
    }

    #[inline]
    fn get_semitones(&self) -> i32 {
        AtomicRigParams::get_semitones(self)
    }

    #[inline]
    fn set_semitones(&self, semitones: i32) {
        AtomicRigParams::set_semitones(self, semitones);
    }

    #[inline]
    fn get_amp(&self) -> AmpChoice {
        AtomicRigParams::get_amp(self)
    }

    #[inline]
    fn set_amp(&self, choice: AmpChoice) {
        AtomicRigParams::set_amp(self, choice);
    }

    #[inline]
    fn get_quality(&self) -> QualityChoice {
        AtomicRigParams::get_quality(self)
    }

    #[inline]
    fn set_quality(&self, choice: QualityChoice) {
        AtomicRigParams::set_quality(self, choice);
    }

    #[inline]
    fn get_prefx(&self) -> PreFxChoice {
        AtomicRigParams::get_prefx(self)
    }

    #[inline]
    fn set_prefx(&self, choice: PreFxChoice) {
        AtomicRigParams::set_prefx(self, choice);
    }

    #[inline]
    fn get_cab(&self) -> CabChoice {
        AtomicRigParams::get_cab(self)
    }

    #[inline]
    fn set_cab(&self, choice: CabChoice) {
        AtomicRigParams::set_cab(self, choice);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_float_param_specs_roundtrip_and_defaults() {
        let store = AtomicRigParams::default();
        for id in FloatParamId::ALL {
            let spec = id.spec();
            let def_plain = store.get_float_plain(id);
            assert!(
                (def_plain - spec.default).abs() < 1e-6,
                "default mismatch for {:?}",
                id
            );
            let norm = store.float_norm(id);
            assert!((0.0..=1.0).contains(&norm));
            assert!((norm - spec.default_norm()).abs() < 1e-5);

            // Roundtrip 0.0, 0.5, 1.0
            store.set_float_norm(id, 0.0);
            assert!((store.get_float_plain(id) - spec.min).abs() < 1e-5);
            store.set_float_norm(id, 1.0);
            assert!((store.get_float_plain(id) - spec.max).abs() < 1e-5);
            store.set_float_norm(id, spec.default_norm());
            assert!((store.get_float_plain(id) - spec.default).abs() <= spec.step.unwrap_or(1e-4));
        }
    }

    #[test]
    fn test_discrete_and_enum_params() {
        let store = AtomicRigParams::default();
        assert_eq!(store.get_amp(), AmpChoice::Rhythm);
        assert_eq!(store.get_quality(), QualityChoice::Full);
        assert_eq!(store.get_prefx(), PreFxChoice::Off);
        assert_eq!(store.get_cab(), CabChoice::Modern4x12);
        assert_eq!(store.get_semitones(), 0);

        store.set_semitones(-25);
        assert_eq!(store.get_semitones(), -12);
        store.set_semitones(25);
        assert_eq!(store.get_semitones(), 12);

        for amp in AmpChoice::ALL {
            store.set_amp(amp);
            assert_eq!(store.get_amp(), amp);
            assert_eq!(AmpChoice::from_u8(amp.as_u8()), amp);
        }
    }

    #[test]
    fn test_non_finite_float_params_fall_back_to_default() {
        let store = AtomicRigParams::default();
        for id in FloatParamId::ALL {
            let spec = id.spec();
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                store.set_float_plain(id, value);
                assert_eq!(store.get_float_plain(id), spec.default, "{id:?} with {value}");
            }
        }
    }
}
