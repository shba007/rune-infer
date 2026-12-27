use crate::config::{EngineKind, ModelConfig};
use crate::types::ModelInfo;
use serde::Deserialize;
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Profile {
    Keyhole,
    LlamaQwen4,
    LlamaMuse,
    LlamaToggle,
    BasaltMuse,
    BasaltQwen4,
    BasaltNone,
}

impl ModelConfig {
    pub(crate) fn reasoning_profile(&self, selected: Option<EngineKind>) -> Option<Profile> {
        if !self.is_local() {
            return None;
        }
        let engine = selected.or_else(|| self.engine_plan().first().copied())?;
        if engine == EngineKind::Keyhole {
            return Some(Profile::Keyhole);
        }
        let profile = *profiles().get(self.id.as_str())?;
        (profile.engine() == engine).then_some(profile)
    }
}

fn profiles() -> &'static BTreeMap<String, Profile> {
    #[derive(Deserialize)]
    struct Registry {
        extensions: Extensions,
    }
    #[derive(Deserialize)]
    struct Extensions {
        reasoning_profiles: BTreeMap<String, Profile>,
    }
    static PROFILES: LazyLock<BTreeMap<String, Profile>> = LazyLock::new(|| {
        match serde_json::from_str::<Registry>(crate::registry_document::MODELS) {
            Ok(registry) => registry.extensions.reasoning_profiles,
            Err(error) => {
                tracing::error!(%error, "Cannot read bundled reasoning profiles");
                BTreeMap::new()
            }
        }
    });
    &PROFILES
}

impl Profile {
    fn engine(self) -> EngineKind {
        match self {
            Self::Keyhole => EngineKind::Keyhole,
            Self::LlamaQwen4 | Self::LlamaMuse | Self::LlamaToggle => EngineKind::LlamaServer,
            Self::BasaltMuse | Self::BasaltQwen4 | Self::BasaltNone => EngineKind::Basalt,
        }
    }

    fn levels(self) -> &'static [&'static str] {
        match self {
            Self::Keyhole => &["none", "low", "medium", "high", "xhigh"],
            Self::LlamaMuse | Self::BasaltMuse => &["low", "medium", "high", "xhigh"],
            Self::BasaltNone | Self::LlamaToggle => &["none"],
            _ => &["none", "low", "high", "xhigh"],
        }
    }

    pub(crate) fn control(self) -> &'static str {
        match self {
            Self::LlamaToggle => "thinking",
            _ => "reasoning_effort",
        }
    }

    fn aliases(self) -> &'static [(&'static str, &'static str)] {
        if self.levels().contains(&"none") {
            &[("off", "none"), ("disabled", "none")]
        } else {
            &[]
        }
    }

    pub(crate) fn resolve(self, effort: &str) -> Result<&'static str, String> {
        self.levels()
            .iter()
            .copied()
            .find(|level| level.eq_ignore_ascii_case(effort))
            .or_else(|| {
                self.aliases()
                    .iter()
                    .find(|(key, _)| key.eq_ignore_ascii_case(effort))
                    .map(|&(_, value)| value)
            })
            .ok_or_else(|| {
                format!(
                    "Unsupported reasoning_effort '{effort}'. Choose one of {}.",
                    self.levels().join(", ")
                )
            })
    }

    pub(crate) fn advertise(self, info: &mut ModelInfo, default: Option<&str>) {
        info.thinking_control = Some(self.control().into());
        info.reasoning_efforts = self.levels().iter().map(|&s| s.into()).collect();
        info.reasoning_effort_aliases = self
            .aliases()
            .iter()
            .map(|&(k, v)| (k.into(), v.into()))
            .collect();
        info.default_reasoning_effort =
            default.and_then(|s| self.resolve(s).ok()).map(String::from);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_registry_model_with_a_default_effort_has_a_profile() {
        let registry: serde_json::Value =
            serde_json::from_str(crate::registry_document::MODELS).unwrap();
        for model in registry["local_models"].as_array().unwrap() {
            let id = model["id"].as_str().unwrap();
            if let Some(effort) = model["catalog"]["sampling"]["reasoning_effort"].as_str() {
                let profile = profiles().get(id).unwrap_or_else(|| panic!("{id}"));
                assert!(profile.resolve(effort).is_ok(), "{id}: {effort}");
            }
        }
    }

    #[test]
    fn every_advertised_profile_accepts_only_its_levels_and_disable_aliases() {
        let registry = profiles();
        assert!(!registry.is_empty());
        for (id, &profile) in registry {
            let mut info = ModelInfo::new(id);
            profile.advertise(&mut info, None);
            let expected: &[&str] = match profile {
                Profile::Keyhole => &["none", "low", "medium", "high", "xhigh"],
                Profile::LlamaMuse | Profile::BasaltMuse => &["low", "medium", "high", "xhigh"],
                Profile::BasaltNone | Profile::LlamaToggle => &["none"],
                Profile::BasaltQwen4 | Profile::LlamaQwen4 => &["none", "low", "high", "xhigh"],
            };
            assert_eq!(info.reasoning_efforts, expected, "{id}");
            for level in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
                assert_eq!(
                    profile.resolve(level).ok(),
                    expected.contains(&level).then_some(level),
                    "{id}: {level}"
                );
            }
            for alias in ["off", "disabled"] {
                assert_eq!(
                    profile.resolve(alias).ok(),
                    expected.contains(&"none").then_some("none"),
                    "{id}: {alias}"
                );
            }
            for (alias, level) in info.reasoning_effort_aliases {
                assert_eq!(profile.resolve(&alias).unwrap(), "none");
                assert_eq!(level, "none");
            }
        }
    }
}
