//! Adapter bridging `nih_plug` (`RigPluginParams` + `ParamSetter`) to `rig_state::ParamBridge`
//! so `rig_plugin` renders the exact same `rig_ui` crate as `rig_standalone`.

use crate::{
    NihAmpChoice, NihCabChoice, NihPreFxChoice, NihQualityChoice, RigPluginParams,
};
use nih_plug::prelude::*;
use rig_state::{
    AmpChoice, BoolParamId, CabChoice, FloatParamId, ParamBridge, PreFxChoice, QualityChoice,
};

pub struct NihParamBridge<'a> {
    params: &'a RigPluginParams,
    setter: &'a ParamSetter<'a>,
}

impl<'a> NihParamBridge<'a> {
    pub fn new(params: &'a RigPluginParams, setter: &'a ParamSetter<'a>) -> Self {
        Self { params, setter }
    }

    #[inline]
    fn float_param(&self, id: FloatParamId) -> &'a FloatParam {
        match id {
            FloatParamId::InputGainDb => &self.params.input_gain_db,
            FloatParamId::GateAmount => &self.params.gate_amount,
            FloatParamId::PreFxDrive => &self.params.prefx_drive,
            FloatParamId::Gain => &self.params.gain,
            FloatParamId::Bass => &self.params.bass,
            FloatParamId::Mid => &self.params.mid,
            FloatParamId::Treble => &self.params.treble,
            FloatParamId::Tight => &self.params.tight,
            FloatParamId::Master => &self.params.master,
            FloatParamId::Resonance => &self.params.resonance,
            FloatParamId::Presence => &self.params.presence,
            FloatParamId::Clarity => &self.params.clarity,
            FloatParamId::Output => &self.params.output,
            FloatParamId::ImpedanceDepth => &self.params.impedance_depth,
            FloatParamId::SpeakerDrive => &self.params.speaker_drive,
            FloatParamId::RoomMix => &self.params.room_mix,
        }
    }

    #[inline]
    fn bool_param(&self, id: BoolParamId) -> &'a BoolParam {
        match id {
            BoolParamId::Bypass => &self.params.bypass,
            BoolParamId::PickupCalib => &self.params.pickup_calib,
            BoolParamId::AutoHum => &self.params.auto_hum,
            BoolParamId::CabBypass => &self.params.cab_bypass,
        }
    }
}

impl ParamBridge for NihParamBridge<'_> {
    fn float_norm(&self, id: FloatParamId) -> f32 {
        self.float_param(id).modulated_normalized_value()
    }

    fn float_unmodulated_norm(&self, id: FloatParamId) -> f32 {
        self.float_param(id).unmodulated_normalized_value()
    }

    fn float_plain(&self, id: FloatParamId) -> f32 {
        self.float_param(id).modulated_plain_value()
    }

    fn float_default_norm(&self, id: FloatParamId) -> f32 {
        self.float_param(id).default_normalized_value()
    }

    fn float_display(&self, id: FloatParamId) -> String {
        self.float_param(id).to_string()
    }

    fn float_compact_display(&self, id: FloatParamId) -> String {
        let p = self.float_param(id);
        let raw = p.to_string();
        if raw.contains('%') || raw.contains("dB") {
            raw
        } else {
            format!("{:.0}%", (p.modulated_plain_value() * 100.0).round())
        }
    }

    fn begin_float(&self, id: FloatParamId) {
        self.setter.begin_set_parameter(self.float_param(id));
    }

    fn set_float_norm(&self, id: FloatParamId, norm: f32) {
        self.setter
            .set_parameter_normalized(self.float_param(id), norm);
    }

    fn end_float(&self, id: FloatParamId) {
        self.setter.end_set_parameter(self.float_param(id));
    }

    fn get_bool(&self, id: BoolParamId) -> bool {
        self.bool_param(id).value()
    }

    fn set_bool(&self, id: BoolParamId, value: bool) {
        let p = self.bool_param(id);
        self.setter.begin_set_parameter(p);
        self.setter.set_parameter(p, value);
        self.setter.end_set_parameter(p);
    }

    fn get_semitones(&self) -> i32 {
        self.params.semitones.value()
    }

    fn set_semitones(&self, semitones: i32) {
        let p = &self.params.semitones;
        self.setter.begin_set_parameter(p);
        self.setter.set_parameter(p, semitones.clamp(-12, 12));
        self.setter.end_set_parameter(p);
    }

    fn get_amp(&self) -> AmpChoice {
        self.params.amp_type.value().into()
    }

    fn set_amp(&self, choice: AmpChoice) {
        let p = &self.params.amp_type;
        self.setter.begin_set_parameter(p);
        self.setter.set_parameter(p, NihAmpChoice::from(choice));
        self.setter.end_set_parameter(p);
    }

    fn get_quality(&self) -> QualityChoice {
        self.params.amp_quality.value().into()
    }

    fn set_quality(&self, choice: QualityChoice) {
        let p = &self.params.amp_quality;
        self.setter.begin_set_parameter(p);
        self.setter.set_parameter(p, NihQualityChoice::from(choice));
        self.setter.end_set_parameter(p);
    }

    fn get_prefx(&self) -> PreFxChoice {
        self.params.prefx_mode.value().into()
    }

    fn set_prefx(&self, choice: PreFxChoice) {
        let p = &self.params.prefx_mode;
        self.setter.begin_set_parameter(p);
        self.setter.set_parameter(p, NihPreFxChoice::from(choice));
        self.setter.end_set_parameter(p);
    }

    fn get_cab(&self) -> CabChoice {
        self.params.cab_preset.value().into()
    }

    fn set_cab(&self, choice: CabChoice) {
        let p = &self.params.cab_preset;
        self.setter.begin_set_parameter(p);
        self.setter.set_parameter(p, NihCabChoice::from(choice));
        self.setter.end_set_parameter(p);
    }
}
