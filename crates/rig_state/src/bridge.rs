//! Host-agnostic parameter bridge implemented by both `AtomicRigParams` (Standalone,
//! Web Remote, MIDI) and `nih_plug` (`rig_plugin` VST3/CLAP wrapper).

use crate::params::{AmpChoice, BoolParamId, CabChoice, FloatParamId, PreFxChoice, QualityChoice};

/// Unified read/write interface used by `rig_ui` so the exact same egui code drives
/// both DAW plugins (`nih_plug::ParamSetter`) and Standalone apps (`AtomicRigParams`).
pub trait ParamBridge {
    fn float_norm(&self, id: FloatParamId) -> f32;
    fn float_unmodulated_norm(&self, id: FloatParamId) -> f32;
    fn float_plain(&self, id: FloatParamId) -> f32;
    fn float_default_norm(&self, id: FloatParamId) -> f32;
    fn float_display(&self, id: FloatParamId) -> String;
    fn float_compact_display(&self, id: FloatParamId) -> String;

    fn begin_float(&self, id: FloatParamId);
    fn set_float_norm(&self, id: FloatParamId, norm: f32);
    fn end_float(&self, id: FloatParamId);

    fn get_bool(&self, id: BoolParamId) -> bool;
    fn set_bool(&self, id: BoolParamId, value: bool);

    fn get_semitones(&self) -> i32;
    fn set_semitones(&self, semitones: i32);

    fn get_amp(&self) -> AmpChoice;
    fn set_amp(&self, choice: AmpChoice);

    fn get_quality(&self) -> QualityChoice;
    fn set_quality(&self, choice: QualityChoice);

    fn get_prefx(&self) -> PreFxChoice;
    fn set_prefx(&self, choice: PreFxChoice);

    fn get_cab(&self) -> CabChoice;
    fn set_cab(&self, choice: CabChoice);
}
